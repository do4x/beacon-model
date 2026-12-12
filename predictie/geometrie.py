"""Harta: cate m2 din fiecare celula de 5 x 5 m vede fiecare camera si cat e de departe de scene."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from comun import COL_CAMERA, SCENE, DateInvalide

STRUCTURI_SCENE = {"main_stage": "nib-350", "arena": "nib-189", "scena_promenada": "nib-195"}
PUNCTE = 5  # 5 x 5 puncte de proba in fiecare celula


def in_metri(lat, lon):
    return (np.asarray(lon) - 28.616) * 80172.67, (np.asarray(lat) - 43.929) * 111320


def _in_inel(x, y, inel) -> np.ndarray:
    px, py = in_metri([p[0] for p in inel], [p[1] for p in inel])
    dentro = np.zeros(len(x), bool)
    for x1, y1, x2, y2 in zip(px, py, px[1:], py[1:]):
        if y1 != y2:
            dentro ^= ((y1 > y) != (y2 > y)) & (x < (x2 - x1) * (y - y1) / (y2 - y1) + x1)
    return dentro


class Harta:
    """Planul de camere vine dintr-un snapshot in formatul snapshot-heatmap.json."""

    def __init__(self, sablon: dict, locatii: dict) -> None:
        self.sablon = sablon
        self.camere = sablon["camere"]
        self.id_camere = [c["camera_id"] for c in self.camere]
        self.celule = list(sablon["densitate_celule_m2"])
        latura = sablon["celula_m"]
        rc = np.array([[int(v) for v in re.fullmatch(r"r(\d+)c(\d+)", c).groups()] for c in self.celule])
        self.colt = np.c_[rc[:, 1], rc[:, 0]] * float(latura)  # (x, y) stanga-jos, fata de originea GPS
        pas = (np.arange(PUNCTE) + 0.5) * latura / PUNCTE
        dx, dy = (v.ravel() for v in np.meshgrid(pas, pas))
        self.arie = np.zeros((len(self.camere), len(self.celule)))
        for i, cam in enumerate(self.camere):
            for exterior, *goluri in cam["camp_vizual_detinut_complet"]:
                px, py = in_metri([p[0] for p in exterior], [p[1] for p in exterior])
                k = np.flatnonzero((self.colt[:, 0] < px.max()) & (self.colt[:, 0] + latura > px.min())
                                   & (self.colt[:, 1] < py.max()) & (self.colt[:, 1] + latura > py.min()))
                x, y = (self.colt[k, 0, None] + dx).ravel(), (self.colt[k, 1, None] + dy).ravel()
                ok = _in_inel(x, y, exterior)
                for gol in goluri:
                    ok &= ~_in_inel(x, y, gol)
                self.arie[i, k] += ok.reshape(len(k), -1).mean(1) * latura ** 2
        self.arie_camera = self.arie.sum(1)
        if (self.arie_camera == 0).any():
            raise DateInvalide("Unele camere nu acopera nicio celula")
        self.arie_celula = self.arie.sum(0)
        # celulele atinse doar pe margine nu prind niciun punct de proba: iau valoarea vecinei
        acoperite = np.flatnonzero(self.arie_celula)
        self.vecina = np.arange(len(self.celule))
        for i in np.flatnonzero(self.arie_celula == 0):
            self.vecina[i] = acoperite[((self.colt[acoperite] - self.colt[i]) ** 2).sum(1).argmin()]

        pozitii = {s["id"]: s["pozitie"] for s in locatii["structuri"]}
        cx, cy = in_metri([c["pozitie"]["lat"] for c in self.camere], [c["pozitie"]["lon"] for c in self.camere])
        t = pd.DataFrame({"tip_zona": [c["tip_zona"] for c in self.camere]})
        for s in SCENE:
            p = pozitii[STRUCTURI_SCENE[s]]
            t[f"dist_{s}_m"] = np.hypot(cx - p["x_m"], cy - p["y_m"])
        t["x_m"], t["y_m"] = cx, cy
        t["scena_apropiata"] = [SCENE[i] for i in t[[f"dist_{s}_m" for s in SCENE]].to_numpy().argmin(1)]
        self.trasaturi = t[COL_CAMERA]

    def vector_celule(self, snapshot: dict) -> np.ndarray:
        d = snapshot["densitate_celule_m2"]
        lipsa = [c for c in self.celule if c not in d]
        if lipsa:
            raise DateInvalide(f"Snapshot {snapshot.get('ts')}: lipsesc {len(lipsa)} celule (alt plan de camere?)")
        return np.array([d[c] for c in self.celule], float)

    def medie_camere(self, celule: np.ndarray) -> np.ndarray:
        return self.arie @ celule / self.arie_camera


def citeste_json(cale: Path) -> dict:
    return json.loads(Path(cale).read_text(encoding="utf-8-sig"))
