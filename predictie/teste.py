"""python teste.py"""
# !!! ARE NEVOIE DE UN FISIER MARE, LOCAL: heatmaps/randuri_referinta.jsonl (~245 MB)
# Doar TestTrasaturi il citeste. Fara el merg: python teste.py TestPredictor
# Nu e in git (GitHub refuza fisierele peste 100 MB). In git se pune doar arhiva .gz (~6 MB).
# Dupa clonare, din radacina proiectului:  gunzip -k heatmaps/randuri_referinta.jsonl.gz

import copy
import unittest
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from comun import AICI, COL_NOAPTE, COL_PROGRAM, RADACINA, DateInvalide, incarca_nopti, trasaturi_noapte, trasaturi_program
from geometrie import citeste_json
from prezice import Predictor

DEMO = AICI / "date-demo"
ACUM = datetime(2026, 8, 15, 22, 30)
SCENA = RADACINA / "heatmaps" / "2230-headliner-central-stage.json"


class TestTrasaturi(unittest.TestCase):
    def test_identice_cu_fisierul_de_antrenare(self):
        d = pd.read_json(RADACINA / "heatmaps" / "randuri_referinta.jsonl", lines=True)
        d = d[d.zile_inainte == 1].drop_duplicates(["noapte_id", "scena_apropiata", "minut_din_seara"])
        nopti = {n.id: n for n in incarca_nopti(DEMO / "program", DEMO / "artisti")}
        calc = pd.DataFrame([{**trasaturi_noapte(nopti[r.noapte_id]), **trasaturi_program(
            nopti[r.noapte_id], r.scena_apropiata, nopti[r.noapte_id].zero + timedelta(minutes=r.minut_din_seara))} for r in d.itertuples()])
        for c in COL_NOAPTE + COL_PROGRAM:
            with self.subTest(coloana=c):
                if c == "scena_headliner":
                    self.assertEqual(list(calc[c]), list(d[c]))
                else:
                    np.testing.assert_allclose(calc[c].astype(float), d[c].astype(float), atol=2e-3)


class TestPredictor(unittest.TestCase):
    def setUp(self):
        self.p = Predictor(DEMO / "program", DEMO / "artisti")
        self.snap = citeste_json(SCENA)

    def test_acum_este_snapshotul(self):
        self.p.adauga_live(self.snap)
        h = self.p.heatmap(ACUM, ACUM)
        for k, v in self.snap["densitate_celule_m2"].items():
            self.assertAlmostEqual(h["densitate_celule_m2"][k], v, delta=0.011)

    def test_format_si_coerenta(self):
        self.p.adauga_live(self.snap)
        model = citeste_json(RADACINA / "snapshot-heatmap.json")
        for minute in (0, 7, 10, 30, 45, 120):
            h = self.p.heatmap(ACUM + timedelta(minutes=minute), ACUM)
            self.assertLessEqual(set(model), set(h))
            self.assertEqual(set(model["densitate_celule_m2"]), set(h["densitate_celule_m2"]))
            for a, b in zip(model["camere"], h["camere"]):
                self.assertLessEqual(set(a), set(b))
                self.assertLessEqual(b["interval_persoane"][0], b["persoane"])
                self.assertLessEqual(b["persoane"], b["interval_persoane"][1])
            self.assertEqual(h["total_persoane_camere"], sum(c["persoane"] for c in h["camere"]))

    def test_nu_foloseste_viitorul(self):
        viitor = copy.deepcopy(self.snap)
        viitor["ts"] = "2026-08-15T22:35"
        self.p.adauga_live(viitor)
        self.assertEqual(self.p.heatmap(ACUM + timedelta(minutes=10), ACUM)["predictie"]["sursa"], "plan")

    def test_camera_offline_foloseste_planul(self):
        self.snap["camere"][0]["status"] = "offline"
        plan = self.p.heatmap(ACUM + timedelta(minutes=10), ACUM)["camere"][0]["densitate_m2"]
        self.p.adauga_live(self.snap)
        h = self.p.heatmap(ACUM + timedelta(minutes=10), ACUM)
        self.assertEqual(h["predictie"]["sursa"], "live")
        self.assertAlmostEqual(h["camere"][0]["densitate_m2"], plan, delta=0.1)

    def test_limite(self):
        self.p.heatmap(ACUM, ACUM - timedelta(days=14))
        for ts, acum in ((ACUM, ACUM + timedelta(minutes=1)), (ACUM, ACUM - timedelta(days=14, minutes=1)), (ACUM.replace(hour=12), ACUM - timedelta(days=1))):
            with self.assertRaises(DateInvalide):
                self.p.heatmap(ts, acum)

    def test_json_urile_din_modele_json(self):
        p = Predictor(RADACINA / "modele-json" / "timetable.json", RADACINA / "modele-json" / "artist.json")
        h = p.heatmap(ACUM, ACUM - timedelta(days=10))
        self.assertEqual(h["predictie"]["bilete_cunoscute"], 58000)  # nu 76000, care apare abia cu 7 zile inainte
        self.assertEqual(len(h["predictie"]["avertismente"]), 2)     # art_001 si art_005 lipsesc


if __name__ == "__main__":
    unittest.main()
