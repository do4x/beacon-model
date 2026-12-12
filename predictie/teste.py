"""python teste.py"""
import copy
import unittest
from datetime import datetime, timedelta

import numpy as np

from comun import AICI, RADACINA, DateInvalide
from geometrie import citeste_json
from prezice import Predictor

DEMO = AICI / "date-demo"
ACUM = datetime(2026, 8, 15, 22, 30)
SCENA = RADACINA / "heatmaps" / "2230-headliner-central-stage.json"


class TestSimulare(unittest.TestCase):
    def test_noaptea_de_referinta_seamana_cu_scenele(self):
        from antreneaza import citeste_istoric
        istoric = {s["ts"]: s["densitate_camere_m2"] for s in citeste_istoric(AICI / "istoric")}
        for f in sorted((RADACINA / "heatmaps").glob("*.json")):
            scena = citeste_json(f)
            ts = datetime.fromisoformat(scena["ts"])
            sim = istoric[ts.replace(minute=ts.minute // 10 * 10).isoformat(timespec="minutes")]
            with self.subTest(scena=f.stem):
                a, b = np.array([(sim[c["camera_id"]], c["densitate_m2"]) for c in scena["camere"]]).T
                self.assertGreater(np.corrcoef(a, b)[0, 1], 0.88)
                oameni = sum(sim[c["camera_id"]] * c["suprafata_detinuta_m2"] for c in scena["camere"])
                self.assertAlmostEqual(oameni / scena["total_persoane_camere"], 1, delta=0.06)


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

    def test_live_simulat_umple_golurile(self):
        p = Predictor(DEMO / "program", DEMO / "artisti", RADACINA / "heatmaps")
        self.assertGreater(p.simuleaza_live(), 40)
        ore = sorted(p.live)
        self.assertLessEqual(max(b - a for a, b in zip(ore, ore[1:])), timedelta(minutes=10))
        h = p.heatmap(ACUM + timedelta(minutes=45), ACUM + timedelta(minutes=45), False)
        self.assertEqual(h["predictie"]["sursa"], "live")
        for k, v in self.snap["densitate_celule_m2"].items():  # scenele raman neatinse
            self.assertAlmostEqual(p.heatmap(ACUM, ACUM, False)["densitate_celule_m2"][k], v, delta=0.011)
            break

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
