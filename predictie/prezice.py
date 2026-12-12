"""Genereaza heatmap-uri prezise in formatul snapshot-heatmap.json.

    python prezice.py --acum 2026-08-15T22:30 --orizonturi 10 20 30
    python prezice.py --acum 2026-08-10T12:00 --ts 2026-08-15T22:30

Cum se alege modelul, pentru fiecare moment cerut:
  +0..+30 min   modelul live, daca exista un snapshot recent de la camere
  +30..+90 min  modelul plan, corectat cu diferenta vazuta la +30, care se stinge treptat
  pana la 14 zile  modelul plan (program, artisti, bilete)
"""
# NU are nevoie de istoricul de antrenare. Ajung fisierele mici:
# predictie/modele/, heatmaps/*.json, locatii/locatii.json, snapshot-heatmap.json, timetable + artisti.

from __future__ import annotations

import argparse
import copy
import json
import threading
from bisect import bisect_right
from collections import OrderedDict
from datetime import datetime, timedelta
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import nnls

from antreneaza import COL_STARE, ORIZONTURI
from comun import (AICI, DIR_MODELE, RADACINA, SCENE, DateInvalide, Noapte, bilete_cunoscute, incarca_nopti,
                   pregateste, trasaturi_noapte, trasaturi_program)
from geometrie import Harta, citeste_json

MAX_ZILE = 14
LIVE_MAX_VECHIME_MIN = 10     # un snapshot mai vechi nu mai e "acum"
TOLERANTA_TREND_MIN = 3
STINGERE_PANA_LA_MIN = 90
GEOMETRIE = ("camp_vizual_detinut", "camp_vizual_detinut_complet")


class Predictor:
    def __init__(self, program: Path, artisti: Path, live: Path | None = None, modele: Path = DIR_MODELE,
                 sablon: Path = RADACINA / "snapshot-heatmap.json", locatii: Path = RADACINA / "locatii" / "locatii.json",
                 referinte: Path = RADACINA / "heatmaps") -> None:
        if not (modele / "meta.json").exists():
            raise DateInvalide(f"Nu exista modele in {modele}. Ruleaza intai: python antreneaza.py")
        self.meta = citeste_json(modele / "meta.json")
        self.modele = {f"{t}_{k}": lgb.Booster(model_str=(modele / f"{t}_{k}.txt").read_text(encoding="utf-8"))
                       for t in ("plan", "live") for k in ("mediu", "jos", "sus")}
        self.locatii = citeste_json(locatii)
        self.harta = Harta(citeste_json(sablon), self.locatii)
        self.nopti = incarca_nopti(program, artisti)
        self.lock = threading.RLock()
        self.cache: OrderedDict[tuple, dict] = OrderedDict()
        self.versiune = 0
        self.live: dict[datetime, dict] = {}
        for f in sorted(Path(live).glob("*.json")) if live else []:
            self.adauga_live(citeste_json(f))
        # cum se aseaza oamenii in campul fiecarei camere, la diverse grade de aglomerare
        ref = [self.harta.vector_celule(citeste_json(f)) for f in sorted(Path(referinte).glob("*.json"))]
        self.ref_celule = np.array(ref or [np.ones(len(self.harta.celule))])
        self.ref_camere = np.array([self.harta.medie_camere(r) for r in self.ref_celule])

    # ---- date live -------------------------------------------------------------------------
    def adauga_live(self, snapshot: dict) -> datetime:
        """Un snapshot real de la camere, in acelasi format. Camerele offline se completeaza din plan."""
        ts = datetime.fromisoformat(snapshot["ts"]).replace(tzinfo=None)
        celule = self.harta.vector_celule(snapshot)
        if not np.isfinite(celule).all() or (celule < 0).any():
            raise DateInvalide(f"Snapshot {ts}: densitati invalide")
        dupa_id = {c["camera_id"]: c for c in snapshot["camere"]}
        online = np.array([dupa_id.get(i, {}).get("status") == "online" for i in self.harta.id_camere])
        incredere = [dupa_id.get(i, {}).get("incredere") for i in self.harta.id_camere]
        camere = np.where(online, self.harta.medie_camere(celule), np.nan)
        with self.lock:
            self.live[ts] = {"celule": celule, "camere": camere, "incredere": incredere, "checkin": snapshot.get("checkin_total_zi")}
            self.versiune += 1
            self.cache.clear()
        return ts

    def simuleaza_live(self, pas_min: int = 10) -> int:
        """DEMO: umple golurile dintre snapshot-urile incarcate cu amestecul vecinilor, din `pas_min` in `pas_min`."""
        with self.lock:
            repere = sorted(self.live)
            for a, b in zip(repere, repere[1:]):
                if b - a > timedelta(hours=3):
                    continue  # alta seara
                A, B, t = self.live[a], self.live[b], a + timedelta(minutes=pas_min)
                while t < b:
                    w = (t - a) / (b - a)
                    mix = lambda x, y: None if x is None or y is None else round(x * (1 - w) + y * w, 3)
                    celule = A["celule"] * (1 - w) + B["celule"] * w
                    self.live[t] = {"celule": celule, "camere": np.where(np.isnan(A["camere"]) | np.isnan(B["camere"]), np.nan, self.harta.medie_camere(celule)),
                                    "incredere": [mix(x, y) for x, y in zip(A["incredere"], B["incredere"])],
                                    "checkin": None if mix(A["checkin"], B["checkin"]) is None else round(mix(A["checkin"], B["checkin"]))}
                    t += timedelta(minutes=pas_min)
            self.versiune += 1
            self.cache.clear()
            return len(self.live) - len(repere)

    def _live_la(self, ts: datetime, toleranta: float, doar_inainte: bool = False):
        ales = [t for t in self.live if abs((t - ts).total_seconds()) <= toleranta * 60 and not (doar_inainte and t > ts)]
        return min(ales, key=lambda t: abs(t - ts)) if ales else None

    # ---- modele ----------------------------------------------------------------------------
    def noaptea(self, ts: datetime) -> Noapte | None:
        return next((n for n in self.nopti if n.deschidere <= ts <= n.inchidere), None)

    def _minut(self, n: Noapte, ts: datetime) -> float:
        return min(max((ts - n.zero).total_seconds() / 60, self.meta["minut_min"]), self.meta["minut_max"])

    @staticmethod
    def _program(n: Noapte, ts: datetime, scene: pd.Series, prefix: str = "") -> pd.DataFrame:
        pe_scena = {s: trasaturi_program(n, s, ts) for s in SCENE}
        return pd.DataFrame([pe_scena[s] for s in scene]).add_prefix(prefix)

    def _ruleaza(self, tip: str, X: pd.DataFrame, scara: float, baza) -> np.ndarray:
        """Rand 0 = mediu, 1 = jos, 2 = sus; interval largit cat a cerut testul pe nopti nevazute."""
        X = pregateste(X[self.meta["coloane"][tip]])
        mediu, jos, sus = (self.modele[f"{tip}_{k}"].predict(X) * scara + baza for k in ("mediu", "jos", "sus"))
        mediu, k = np.clip(mediu, 0, None), self.meta["largire_interval"][tip]
        return np.array([mediu, np.clip(mediu - k * np.clip(mediu - jos, 0, None), 0, None), mediu + k * np.clip(sus - mediu, 0, None)])

    def _plan(self, n: Noapte, ts: datetime, acum: datetime) -> np.ndarray:
        zile, bilete = bilete_cunoscute(n, acum)
        X = pd.concat([self.harta.trasaturi, self._program(n, ts, self.harta.trasaturi.scena_apropiata)], axis=1)
        X = X.assign(**trasaturi_noapte(n), minut_din_seara=self._minut(n, ts), zile_inainte=zile)
        return self._ruleaza("plan", X, bilete / 1e4, 0)

    def _live(self, n: Noapte, t0: datetime, acum: datetime, h: int) -> np.ndarray:
        """Predictie la t0 + h. Camerele fara date raman NaN."""
        scara = bilete_cunoscute(n, acum)[1] / 1e4
        zona = self.harta.trasaturi.tip_zona
        stare = lambda t: pd.Series(self.live[t]["camere"])
        d = stare(t0)
        zona_acum = d.groupby(zona).transform("mean")
        trend = {}
        for m in (10, 20):
            t = self._live_la(t0 - timedelta(minutes=m), TOLERANTA_TREND_MIN)
            trend[m] = stare(t) if t else pd.Series(np.nan, index=d.index)
        X = pd.concat([self.harta.trasaturi, self._program(n, t0 + timedelta(minutes=h), self.harta.trasaturi.scena_apropiata),
                       self._program(n, t0, self.harta.trasaturi.scena_apropiata, "acum_")], axis=1)
        X = X.assign(minut_din_seara=self._minut(n, t0 + timedelta(minutes=h)), orizont_min=h, densitate_acum=d,
                     trend_10=d - trend[10], trend_20=d - trend[20], zona_acum=zona_acum,
                     zona_trend_10=zona_acum - trend[10].groupby(zona).transform("mean"), total_acum=d.mean())
        X[COL_STARE] = X[COL_STARE] / scara
        return self._ruleaza("live", X, scara, d.to_numpy())

    def _camere(self, n: Noapte, ts: datetime, acum: datetime):
        plan = self._plan(n, ts, acum)
        t0 = self._live_la(acum, LIVE_MAX_VECHIME_MIN, doar_inainte=True)
        if t0 is None or not n.deschidere <= t0 <= n.inchidere:
            return plan, "plan", None
        h = (ts - t0).total_seconds() / 60
        if h >= STINGERE_PANA_LA_MIN:
            return plan, "plan", None
        if h <= ORIZONTURI[-1]:
            repere = (0, *ORIZONTURI)
            i = min(bisect_right(repere, h), len(repere) - 1)
            a, b = repere[i - 1], repere[i]
            d0 = self.live[t0]["camere"]
            la = lambda m: np.array([d0] * 3) if m == 0 else self._live(n, t0, acum, m)
            w = (h - a) / (b - a)
            r, sursa = (la(b) if w == 1 else la(a) if w == 0 else (1 - w) * la(a) + w * la(b)), "live"
        else:
            w = (STINGERE_PANA_LA_MIN - h) / (STINGERE_PANA_LA_MIN - ORIZONTURI[-1])
            la30 = self._live(n, t0, acum, ORIZONTURI[-1])
            r = np.clip(plan + w * (la30 - self._plan(n, t0 + timedelta(minutes=ORIZONTURI[-1]), acum)), 0, None)
            r[1], r[2], sursa = np.minimum(r[1], r[0]), np.maximum(r[2], r[0]), "live+plan"
        return np.where(np.isnan(r), plan, r), sursa, t0

    def _celule(self, camere: np.ndarray, t0: datetime | None) -> np.ndarray:
        """Imparte media fiecarei camere pe celulele ei, dupa tiparul live sau al scenelor de referinta."""
        # ce amestec de scene seamana cel mai bine cu densitatile prezise
        w, _ = nnls(self.ref_camere.T, camere)
        tipar = np.tile(w @ self.ref_celule + 1e-6, (len(camere), 1))
        tipar /= ((self.harta.arie * tipar).sum(1) / self.harta.arie_camera)[:, None]
        maxim = self.ref_celule.max()
        if t0:
            s = self.live[t0]
            maxim = max(maxim, s["celule"].max())
            bun = np.nan_to_num(s["camere"]) > 0.05
            tipar[bun] = s["celule"] / s["camere"][bun, None]
        # nicio celula peste cea mai mare densitate observata: tiparul se aplatizeaza, totalul ramane
        varf = np.where(self.harta.arie > 0, tipar, 0).max(1)
        a = np.clip((maxim / np.maximum(camere, 1e-9) - 1) / np.maximum(varf - 1, 1e-9), 0, 1)[:, None]
        tipar = 1 + a * (tipar - 1)
        celule = (self.harta.arie * tipar * camere[:, None]).sum(0) / np.maximum(self.harta.arie_celula, 1e-9)
        vecina, margine = self.harta.vecina, self.harta.arie_celula == 0
        if t0:
            live = self.live[t0]["celule"]
            return np.where(margine, np.minimum(live * celule[vecina] / np.maximum(live[vecina], 0.05), maxim), celule)
        return celule[vecina]

    # ---- iesire ----------------------------------------------------------------------------
    def heatmap(self, ts: datetime, acum: datetime, geometrie: bool = True) -> dict:
        ts, acum = (t.replace(tzinfo=None, second=0, microsecond=0) for t in (ts, acum))
        if ts < acum:
            raise DateInvalide("Momentul cerut e in trecut")
        if ts > acum + timedelta(days=MAX_ZILE):
            raise DateInvalide(f"Se poate prezice cu cel mult {MAX_ZILE} zile inainte")
        with self.lock:
            cheie = (ts, acum, self.versiune)
            if cheie not in self.cache:
                self.cache[cheie] = self._calculeaza(ts, acum)
                if len(self.cache) > 256:
                    self.cache.popitem(last=False)
            out = copy.deepcopy(self.cache[cheie])
        if geometrie:
            for cam, sablon in zip(out["camere"], self.harta.camere):
                cam.update({k: sablon[k] for k in GEOMETRIE})
        return out

    def _calculeaza(self, ts: datetime, acum: datetime) -> dict:
        n = self.noaptea(ts)
        if n is None:
            raise DateInvalide("Festivalul e inchis la ora ceruta (nicio seara in program)")
        camere, sursa, t0 = self._camere(n, ts, acum)
        arie = self.harta.arie_camera
        celule = self._celule(camere[0], t0)
        total = float(self.harta.arie_celula @ celule)
        plafon = min(1.0, n.capacitate / total) if total else 1.0
        celule = np.round(celule * plafon, 2)
        dens = self.harta.medie_camere(celule)
        mijloc = np.maximum(camere[0], 1e-9)
        jos, sus = dens * camere[1] / mijloc, np.maximum(dens, dens * camere[2] / mijloc)
        s, scala = self.harta.sablon, self.harta.sablon["scala_densitate"]
        live = self.live.get(t0) if t0 else None
        out_camere = []
        for i, c in enumerate(self.harta.camere):
            d = float(dens[i])
            out_camere.append({
                **{k: c[k] for k in ("camera_id", "camera_aplicatie", "tip_zona", "tip_zona_snapshot") if k in c},
                "status": "prezis", "pozitie": c["pozitie"],
                "suprafata_detinuta_m2": c["suprafata_detinuta_m2"], "persoane": round(d * arie[i]), "densitate_m2": round(d, 3),
                "densitate_max_m2": float(celule[self.harta.arie[i] > 0].max()),
                "distanta_echiv_m": round(d ** -0.5, 2) if d >= 0.005 else None,
                "culoare": next(x["culoare"] for x in scala if x["pana_la_pers_m2"] is None or d <= x["pana_la_pers_m2"]),
                "intensitate": round(min(d / s["prag_alerta_pers_m2"], 1), 3),
                "incredere": live["incredere"][i] if live else None,
                "interval_persoane": [round(float(jos[i] * arie[i])), round(float(sus[i] * arie[i]))]})
        zile, bilete = bilete_cunoscute(n, acum)
        return {
            "ts": ts.isoformat(timespec="minutes"), "numarare_unica": True, "simulat": self.meta["date_simulate"],
            "nota": "PREDICTIE LightGBM, nu masuratoare." + (" Modelul e antrenat pe nopti simulate." if self.meta["date_simulate"] else ""),
            **{k: s[k] for k in ("numar_camere", "suprafata_acoperita_m2", "suprafata_festival_m2", "suprafata_libera_m2")},
            "total_persoane_camere": sum(c["persoane"] for c in out_camere),
            "checkin_total_zi": live["checkin"] if live else None,
            "scalat_de_plafon": plafon < 1,
            **{k: s[k] for k in ("scala_densitate", "prag_alerta_pers_m2", "prag_monitorizare_pers_m2", "celula_m")},
            "densitate_celule_m2": dict(zip(self.harta.celule, celule.tolist())),
            "camere": out_camere,
            "predictie": {"generat_pentru": acum.isoformat(timespec="minutes"), "orizont_min": round((ts - acum).total_seconds() / 60),
                          "sursa": sursa, "snapshot_live": t0.isoformat(timespec="minutes") if t0 else None, "noapte_id": n.id,
                          "bilete_cunoscute": bilete, "bilete_zile_inainte": zile, "model_antrenat_la": self.meta["antrenat_la"],
                          "avertismente": n.avertismente}}


def argumente(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--program", type=Path, default=AICI / "date-demo" / "program", help="fisier sau folder cu timetable-uri")
    ap.add_argument("--artisti", type=Path, default=AICI / "date-demo" / "artisti", help="fisier sau folder cu artisti")
    ap.add_argument("--live", type=Path, help="folder cu snapshot-uri de la camere (formatul snapshot-heatmap.json)")
    ap.add_argument("--modele", type=Path, default=DIR_MODELE)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    argumente(ap)
    ap.add_argument("--acum", type=datetime.fromisoformat, default=datetime.now(), help="momentul curent (pentru demo)")
    ap.add_argument("--ts", type=datetime.fromisoformat, nargs="*", default=[], help="momente exacte")
    ap.add_argument("--orizonturi", type=int, nargs="*", default=[], help="minute fata de acum, ex: 10 20 30")
    ap.add_argument("--iesire", type=Path, default=AICI / "predictii")
    a = ap.parse_args()
    momente = a.ts + [a.acum + timedelta(minutes=m) for m in (a.orizonturi or ([] if a.ts else ORIZONTURI))]
    try:
        p = Predictor(a.program, a.artisti, a.live, a.modele)
        a.iesire.mkdir(parents=True, exist_ok=True)
        for ts in momente:
            h = p.heatmap(ts, a.acum)
            f = a.iesire / f"heatmap-{ts:%Y-%m-%dT%H%M}.json"
            f.write_text(json.dumps(h, ensure_ascii=False), encoding="utf-8")
            print(f"{f}  {h['total_persoane_camere']} persoane  ({h['predictie']['sursa']})")
    except (DateInvalide, KeyError) as e:
        raise SystemExit(f"Eroare: {e}")


if __name__ == "__main__":
    main()
