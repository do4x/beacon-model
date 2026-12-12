"""Antreneaza cele doua modele LightGBM si masoara eroarea pe nopti nevazute (10-20 de minute).

    python antreneaza.py
    python antreneaza.py --randuri ../heatmaps/randuri_referinta.jsonl alte_nopti.jsonl

plan: programul serii + bilete -> densitatea pe camera, la orice ora (pana la 14 zile inainte)
live: densitatile de acum + program -> schimbarea peste 10/20/30 de minute

Ambele invata densitatea la 10.000 de bilete vandute: cu putine nopti, asta generalizeaza mult
mai bine decat densitatea bruta.
"""
# !!! ARE NEVOIE DE UN FISIER MARE, LOCAL: heatmaps/randuri_referinta.jsonl (~245 MB)
# Fara el nu se poate antrena. Alt fisier, in acelasi format: --randuri CALE
# Nu e in git (GitHub refuza fisierele peste 100 MB). In git se pune doar arhiva .gz (~6 MB).
# Dupa clonare, din radacina proiectului:  gunzip -k heatmaps/randuri_referinta.jsonl.gz

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from comun import COL_CAMERA, COL_NOAPTE, COL_PROGRAM, DIR_MODELE, RADACINA, pregateste

ORIZONTURI = (10, 20, 30)
PAS_MIN = 10
COL_TIMP = COL_PROGRAM + ["minut_din_seara"]
COL_PLAN = COL_CAMERA + COL_TIMP + COL_NOAPTE + ["zile_inainte"]
COL_STARE = ["densitate_acum", "trend_10", "trend_20", "zona_acum", "zona_trend_10", "total_acum"]
COL_TREND = ["trend_10", "trend_20", "zona_trend_10"]
COL_LIVE = COL_STARE + ["orizont_min"] + COL_CAMERA + COL_TIMP + [f"acum_{c}" for c in COL_PROGRAM]
NECESARE = {"noapte_id", "camera_id", "suprafata_m2", "densitate_m2", "bilete_vandute_pana_acum", *COL_PLAN}

PARAMETRI = dict(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=100, subsample=0.8,
                 subsample_freq=1, colsample_bytree=0.7, random_state=0, verbose=-1)
OBIECTIVE = {"mediu": {}, "jos": {"objective": "quantile", "alpha": 0.1}, "sus": {"objective": "quantile", "alpha": 0.9}}


def citeste(cai: list[Path]) -> pd.DataFrame:
    d = pd.concat([pd.read_json(c, lines=True) for c in cai], ignore_index=True)
    if lipsa := NECESARE - set(d.columns):
        raise SystemExit(f"Lipsesc coloanele: {sorted(lipsa)}")
    if d.duplicated(["noapte_id", "camera_id", "minut_din_seara", "zile_inainte"]).any():
        raise SystemExit("Exista randuri duplicate (aceeasi noapte, camera, ora si zile_inainte)")
    if not np.isfinite(d.densitate_m2).all() or (d.densitate_m2 < 0).any() or (d.bilete_vandute_pana_acum <= 0).any():
        raise SystemExit("Densitati sau bilete invalide")
    return d


def camere_referinta(d: pd.DataFrame) -> list[dict]:
    """Planul de camere din date: de aici vine totalul de oameni, oricare ar fi planul afisat."""
    return d.drop_duplicates("camera_id")[["camera_id", "suprafata_m2", *COL_CAMERA]].to_dict("records")


def set_plan(d: pd.DataFrame):
    scara = d.bilete_vandute_pana_acum.to_numpy() / 1e4
    return pregateste(d[COL_PLAN]), d.densitate_m2.to_numpy() / scara, scara, d


def set_live(d: pd.DataFrame):
    d = d[d.zile_inainte == d.groupby("noapte_id").zile_inainte.transform("min")]
    d = d.sort_values(["noapte_id", "camera_id", "minut_din_seara"]).reset_index(drop=True)
    g = d.groupby(["noapte_id", "camera_id"])
    if not (g.minut_din_seara.diff().dropna() == PAS_MIN).all():
        raise SystemExit(f"Modelul live are nevoie de un rand la fiecare {PAS_MIN} minute, fara goluri")
    d["densitate_acum"] = d.densitate_m2
    d["zona_acum"] = d.groupby(["noapte_id", "minut_din_seara", "tip_zona"]).densitate_m2.transform("mean")
    d["total_acum"] = d.groupby(["noapte_id", "minut_din_seara"]).densitate_m2.transform("mean")
    d["trend_10"] = d.densitate_m2 - g.densitate_m2.shift(1)
    d["trend_20"] = d.densitate_m2 - g.densitate_m2.shift(2)
    d["zona_trend_10"] = d.zona_acum - g.zona_acum.shift(1)
    bucati = []
    for h in ORIZONTURI:
        q = d.copy()
        for c in COL_TIMP:
            if c in COL_PROGRAM:
                q[f"acum_{c}"] = d[c].astype(float)
            q[c] = g[c].shift(-h // PAS_MIN).astype(float)  # programul e cunoscut dinainte
        q["viitor"], q["orizont_min"] = g.densitate_m2.shift(-h // PAS_MIN), h
        bucati.append(q[q.viitor.notna()])
    q = pd.concat(bucati, ignore_index=True)
    scara = q.bilete_vandute_pana_acum.to_numpy() / 1e4
    X = pregateste(q[COL_LIVE])
    X[COL_STARE] = X[COL_STARE].div(scara, axis=0)
    return X, (q.viitor - q.densitate_acum).to_numpy() / scara, scara, q


def antreneaza(X, y, scara, obiectiv: dict, live: bool) -> lgb.LGBMRegressor:
    if live:  # si fara trend, ca sa mearga de la primul snapshot al serii
        fara = X.copy()
        fara[COL_TREND] = np.nan
        X, y, scara = pd.concat([X, fara]), np.r_[y, y], np.r_[scara, scara]
    return lgb.LGBMRegressor(**PARAMETRI, **obiectiv).fit(X, y, sample_weight=scara)


def pe_nopti_nevazute(X, y, scara, nopti, live) -> dict[str, np.ndarray]:
    p = {k: np.zeros(len(y)) for k in OBIECTIVE}
    grupe = np.array_split(np.unique(nopti), min(10, len(np.unique(nopti))))
    for n in grupe:
        test = np.isin(nopti, n)
        for k, ob in OBIECTIVE.items():
            p[k][test] = antreneaza(X[~test], y[~test], scara[~test], ob, live).predict(X[test]) * scara[test]
        print(f"  {'live' if live else 'plan'}: testat pe {', '.join(n)}", flush=True)
    return p


def largire_interval(real, p) -> float:
    """Cat trebuie largit intervalul ca sa prinda ~80% din valorile de pe nopti nevazute."""
    m = p["mediu"] >= 0.3
    for k in np.arange(1, 6.01, 0.1):
        if acoperire(real, p, k, m) >= 0.8:
            return round(float(k), 1)
    return 6.0


def acoperire(real, p, k, m) -> float:
    jos = p["mediu"] - k * np.clip(p["mediu"] - p["jos"], 0, None)
    sus = p["mediu"] + k * np.clip(p["sus"] - p["mediu"], 0, None)
    return float(((real >= jos - 1e-9) & (real <= sus + 1e-9))[m].mean())


def masoara(real, pred, baza, m) -> dict:
    e, b, plin, alerta = np.abs(pred - real), np.abs(baza - real), m & (real >= 2), m & (real >= 3.5)
    return {"eroare_medie": round(float(e[m].mean()), 4), "eroare_varianta_simpla": round(float(b[m].mean()), 4),
            "eroare_unde_e_peste_2": round(float(e[plin].mean()), 3), "varianta_simpla_unde_e_peste_2": round(float(b[plin].mean()), 3),
            "peste_3_5_total": int(alerta.sum()), "peste_3_5_prinse": int((pred[alerta] >= 3.5).sum()),
            "alarme_false_3_5": int((m & (pred >= 3.5) & (real < 3.5)).sum())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--randuri", type=Path, nargs="+", default=[RADACINA / "heatmaps" / "randuri_referinta.jsonl"])
    ap.add_argument("--iesire", type=Path, default=DIR_MODELE)
    a = ap.parse_args()
    d = citeste(a.randuri)
    nopti = sorted(d.noapte_id.unique())
    if len(nopti) < 3:
        raise SystemExit("Sunt necesare cel putin 3 nopti")
    print(f"{len(d)} randuri, {len(nopti)} nopti")
    meta = {"antrenat_la": datetime.now().isoformat(timespec="seconds"), "nopti": nopti, "randuri": len(d), "camere_referinta": camere_referinta(d),
            "coloane": {"plan": COL_PLAN, "live": COL_LIVE}, "largire_interval": {}, "evaluare_nopti_nevazute": {}}

    X, y, scara, q = set_plan(d)
    p = pe_nopti_nevazute(X, y, scara, q.noapte_id.to_numpy(), live=False)
    p["mediu"] = np.clip(p["mediu"], 0, None)
    real = q.densitate_m2.to_numpy()
    # varianta simpla: media celorlalte nopti, aceeasi camera si ora
    g = q.groupby(["camera_id", "minut_din_seara", "zile_inainte"]).densitate_m2
    simplu = ((g.transform("sum") - real) / (g.transform("count") - 1)).to_numpy()
    meta["largire_interval"]["plan"] = largire_interval(real, p)
    meta["evaluare_nopti_nevazute"]["plan"] = {f"{z} zile inainte": masoara(real, p["mediu"], simplu, (q.zile_inainte == z).to_numpy())
                                               for z in sorted(q.zile_inainte.unique())}
    finale = {f"plan_{k}": antreneaza(X, y, scara, ob, False) for k, ob in OBIECTIVE.items()}

    X, y, scara, q = set_live(d)
    p = pe_nopti_nevazute(X, y, scara, q.noapte_id.to_numpy(), live=True)
    acum, real = q.densitate_acum.to_numpy(), q.viitor.to_numpy()
    p = {k: v + acum for k, v in p.items()}
    p["mediu"] = np.clip(p["mediu"], 0, None)
    meta["largire_interval"]["live"] = largire_interval(real, p)
    meta["evaluare_nopti_nevazute"]["live"] = {f"+{h} min": masoara(real, p["mediu"], acum, (q.orizont_min == h).to_numpy()) for h in ORIZONTURI}
    finale |= {f"live_{k}": antreneaza(X, y, scara, ob, True) for k, ob in OBIECTIVE.items()}

    a.iesire.mkdir(parents=True, exist_ok=True)
    for nume, m in finale.items():
        # nu save_model(): pe Windows nu accepta mereu diacritice in cale
        (a.iesire / f"{nume}.txt").write_text(m.booster_.model_to_string(), encoding="utf-8", newline="\n")
    (a.iesire / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: meta[k] for k in ("largire_interval", "evaluare_nopti_nevazute")}, ensure_ascii=False, indent=2))
    print(f"Salvat in {a.iesire}")


if __name__ == "__main__":
    main()
