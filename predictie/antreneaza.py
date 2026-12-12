"""Antreneaza cele doua modele LightGBM si masoara eroarea pe nopti nevazute.

    python antreneaza.py                                              # noptile simulate (simuleaza.py)
    python antreneaza.py --istoric DIR --program DIR --artisti DIR    # datele voastre

Istoricul = un snapshot la 10 minute, ca linii JSON (.jsonl / .jsonl.gz) sau fisiere .json. Fiecare are "ts" si
fie "densitate_camere_m2": {"cam_01": 1.2, ...}, fie "camere": [...] ca in snapshot-heatmap.json.

plan: programul serii + bilete -> densitatea pe camera, la orice ora (pana la 14 zile inainte)
live: densitatile de acum + program -> schimbarea peste 10/20/30 de minute

Ambele invata densitatea la 10.000 de bilete vandute, ca sa mearga si pe seri mai mari sau mai mici.
"""
# NU mai e nevoie de randuri_referinta.jsonl (245 MB). Istoricul simulat e mic si sta in git:
# istoric/istoric-simulat.jsonl.gz. Istoricul REAL de la camere poate fi mare: tineti-l local.
from __future__ import annotations

import argparse
import gzip
import json
from datetime import datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from comun import (AICI, COL_CAMERA, COL_NOAPTE, COL_PROGRAM, DIR_MODELE, RADACINA, SCENE, DateInvalide, incarca_nopti, pregateste,
                   trasaturi_noapte, trasaturi_program)
from geometrie import Harta, citeste_json

ORIZONTURI = (10, 20, 30)
PAS_MIN = 10
ZILE_INAINTE = (30, 14, 7, 1)
COL_TIMP = COL_PROGRAM + ["minut_din_seara"]
COL_PLAN = COL_CAMERA + COL_TIMP + COL_NOAPTE + ["zile_inainte"]
COL_STARE = ["densitate_acum", "trend_10", "trend_20", "zona_acum", "zona_trend_10", "total_acum"]
COL_TREND = ["trend_10", "trend_20", "zona_trend_10"]
COL_LIVE = COL_STARE + ["orizont_min"] + COL_CAMERA + COL_TIMP + [f"acum_{c}" for c in COL_PROGRAM]

PARAMETRI = dict(n_estimators=500, learning_rate=0.06, num_leaves=63, min_child_samples=60, subsample=0.8,
                 subsample_freq=1, colsample_bytree=0.7, random_state=0, verbose=-1)
OBIECTIVE = {"mediu": {}, "jos": {"objective": "quantile", "alpha": 0.1}, "sus": {"objective": "quantile", "alpha": 0.9}}


def citeste_istoric(cale: Path):
    fisiere = sorted(f for f in cale.rglob("*") if f.name.endswith((".json", ".jsonl", ".jsonl.gz"))) if cale.is_dir() else [cale]
    for f in fisiere:
        if f.suffix == ".json":
            yield citeste_json(f)
            continue
        with (gzip.open if f.suffix == ".gz" else open)(f, "rt", encoding="utf-8") as linii:
            yield from (json.loads(linie) for linie in linii if linie.strip())


def construieste(istoric: Path, program: Path, artisti: Path, harta: Harta) -> pd.DataFrame:
    """Un rand pe (noapte, moment, camera), cu aceleasi functii ca la predictie."""
    nopti, bucati, sarite = incarca_nopti(program, artisti), [], 0
    scene_camere = harta.trasaturi.scena_apropiata
    for s in citeste_istoric(istoric):
        ts = datetime.fromisoformat(s["ts"]).replace(tzinfo=None)
        n = next((n for n in nopti if n.deschidere <= ts <= n.inchidere), None)
        dens = s.get("densitate_camere_m2") or {c["camera_id"]: c["densitate_m2"] for c in s.get("camere", []) if c["status"] == "online"}
        if n is None or not n.vanzari:
            sarite += 1
            continue
        if set(dens) - set(harta.id_camere):
            raise DateInvalide(f"{ts}: camere necunoscute, alt plan de camere decat snapshot-heatmap.json")
        pe_scena = {sc: trasaturi_program(n, sc, ts) for sc in SCENE}
        b = pd.concat([harta.trasaturi, pd.DataFrame([pe_scena[sc] for sc in scene_camere])], axis=1)
        bucati.append(b.assign(**trasaturi_noapte(n), noapte_id=n.id, ts=ts, camera=range(len(b)), simulat=bool(s.get("simulat")),
                               minut_din_seara=(ts - n.zero).total_seconds() / 60, densitate=[dens.get(i, np.nan) for i in harta.id_camere]))
    if sarite:
        print(f"Atentie: {sarite} snapshot-uri fara program sau fara vanzari de bilete, sarite")
    if not bucati:
        raise DateInvalide("Niciun snapshot folosibil")
    d = pd.concat(bucati, ignore_index=True)
    if d.duplicated(["ts", "camera"]).any():
        raise DateInvalide("Snapshot-uri duplicate")
    if (d.densitate < 0).any() or np.isinf(d.densitate).any():
        raise DateInvalide("Densitati invalide")
    vanzari = {n.id: n.vanzari for n in nopti}
    # fiecare rand vede vanzarile dintr-un singur moment ales la intamplare, ca sa nu repetam datele
    zile = np.random.default_rng(0).choice(ZILE_INAINTE, len(d))
    stiute = {(i, z): min((v for v in vz if v[0] >= z), default=vz[0]) for i, vz in vanzari.items() if vz for z in (0, *ZILE_INAINTE)}
    alese = [stiute[i, z] for i, z in zip(d.noapte_id, zile)]
    d["zile_inainte"], d["bilete_plan"] = [a[0] for a in alese], [a[1] for a in alese]
    d["bilete_azi"] = [stiute[i, 0][1] for i in d.noapte_id]
    if (d[["bilete_plan", "bilete_azi"]] <= 0).any().any():
        raise DateInvalide("Vanzari de bilete zero sau negative")
    return d


def set_plan(d: pd.DataFrame):
    d = d[d.densitate.notna()].reset_index(drop=True)
    scara = d.bilete_plan.to_numpy() / 1e4
    return pregateste(d[COL_PLAN]), d.densitate.to_numpy() / scara, scara, d


def set_live(d: pd.DataFrame):
    moment = d.groupby("ts").densitate
    d = d.assign(zona_acum=d.groupby(["ts", "tip_zona"]).densitate.transform("mean"), total_acum=moment.transform("mean"))
    d = d.set_index(["camera", "ts"])
    la = lambda col, minute: d[col].reindex(pd.MultiIndex.from_arrays(
        [d.index.get_level_values(0), d.index.get_level_values(1) + pd.Timedelta(minutes=minute)])).to_numpy()
    d["densitate_acum"] = d.densitate
    d["trend_10"], d["trend_20"] = d.densitate - la("densitate", -10), d.densitate - la("densitate", -20)
    d["zona_trend_10"] = d.zona_acum - la("zona_acum", -10)
    bucati = []
    for h in ORIZONTURI:
        q = d.copy()
        for c in COL_TIMP:
            if c in COL_PROGRAM:
                q[f"acum_{c}"] = d[c].astype(float)
            q[c] = la(c, h).astype(float)  # programul e cunoscut dinainte
        q["viitor"], q["orizont_min"] = la("densitate", h), h
        bucati.append(q[q.viitor.notna() & q.densitate_acum.notna()])
    q = pd.concat(bucati).reset_index()
    if q.empty:
        raise DateInvalide(f"Modelul live are nevoie de snapshot-uri la fiecare {PAS_MIN} minute")
    scara = q.bilete_azi.to_numpy() / 1e4
    X = pregateste(q[COL_LIVE])
    X[COL_STARE] = X[COL_STARE].div(scara, axis=0)
    return X, (q.viitor - q.densitate_acum).to_numpy() / scara, scara, q


def antreneaza(X, y, scara, obiectiv: dict, live: bool) -> lgb.LGBMRegressor:
    if live:  # o treime fara trend, ca sa mearga si de la primul snapshot al serii
        X = X.copy()
        X.loc[np.random.default_rng(1).random(len(X)) < 0.33, COL_TREND] = np.nan
    return lgb.LGBMRegressor(**PARAMETRI, **obiectiv).fit(X, y, sample_weight=scara)


def pe_nopti_nevazute(X, y, scara, nopti, live) -> dict[str, np.ndarray]:
    p = {k: np.zeros(len(y)) for k in OBIECTIVE}
    amestecate = np.random.default_rng(2).permutation(np.unique(nopti))
    grupe = np.array_split(amestecate, min(5, len(amestecate)))
    for i, g in enumerate(grupe, 1):
        test = np.isin(nopti, g)
        for k, ob in OBIECTIVE.items():
            p[k][test] = antreneaza(X[~test], y[~test], scara[~test], ob, live).predict(X[test]) * scara[test]
        print(f"  {'live' if live else 'plan'}: test {i}/{len(grupe)}, pe {len(g)} nopti nevazute", flush=True)
    return p


def acoperire(real, p, k, m) -> float:
    jos = p["mediu"] - k * np.clip(p["mediu"] - p["jos"], 0, None)
    sus = p["mediu"] + k * np.clip(p["sus"] - p["mediu"], 0, None)
    return float(((real >= jos - 1e-9) & (real <= sus + 1e-9))[m].mean())


def largire_interval(real, p) -> float:
    """Cat trebuie largit intervalul ca sa prinda ~80% din valorile de pe nopti nevazute."""
    m = p["mediu"] >= 0.3
    return next((round(float(k), 1) for k in np.arange(1, 6.01, 0.1) if acoperire(real, p, k, m) >= 0.8), 6.0)


def masoara(real, pred, baza, m) -> dict:
    e, b, plin, alerta = np.abs(pred - real), np.abs(baza - real), m & (real >= 2), m & (real >= 3.5)
    medie = lambda v, unde: round(float(v[unde].mean()), 4) if unde.any() else None
    return {"eroare_medie": medie(e, m), "eroare_varianta_simpla": medie(b, m),
            "eroare_unde_e_peste_2": medie(e, plin), "varianta_simpla_unde_e_peste_2": medie(b, plin),
            "peste_3_5_total": int(alerta.sum()), "peste_3_5_prinse": int((pred[alerta] >= 3.5).sum()),
            "peste_3_5_prinse_varianta_simpla": int((baza[alerta] >= 3.5).sum()),
            "alarme_false_3_5": int((m & (pred >= 3.5) & (real < 3.5)).sum())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--istoric", type=Path, default=AICI / "istoric")
    ap.add_argument("--program", type=Path, default=AICI / "date-demo" / "program")
    ap.add_argument("--artisti", type=Path, default=AICI / "date-demo" / "artisti")
    ap.add_argument("--iesire", type=Path, default=DIR_MODELE)
    a = ap.parse_args()
    harta = Harta(citeste_json(RADACINA / "snapshot-heatmap.json"), citeste_json(RADACINA / "locatii" / "locatii.json"))
    try:
        d = construieste(a.istoric, a.program, a.artisti, harta)
    except DateInvalide as e:
        raise SystemExit(f"Eroare: {e}")
    nopti = sorted(d.noapte_id.unique())
    if len(nopti) < 3:
        raise SystemExit("Sunt necesare cel putin 3 nopti")
    print(f"{d.ts.nunique()} snapshot-uri, {len(nopti)} nopti", flush=True)
    meta = {"antrenat_la": datetime.now().isoformat(timespec="seconds"), "date_simulate": bool(d.simulat.any()), "nopti": nopti,
            "snapshoturi": int(d.ts.nunique()), "minut_min": float(d.minut_din_seara.min()), "minut_max": float(d.minut_din_seara.max()),
            "coloane": {"plan": COL_PLAN, "live": COL_LIVE}, "largire_interval": {}, "evaluare_nopti_nevazute": {}}

    X, y, scara, q = set_plan(d)
    p = pe_nopti_nevazute(X, y, scara, q.noapte_id.to_numpy(), live=False)
    p["mediu"] = np.clip(p["mediu"], 0, None)
    real = q.densitate.to_numpy()
    # varianta simpla: media celorlalte nopti la aceeasi camera si ora, inmultita cu biletele vandute
    cheie = [q.camera, (q.minut_din_seara // 10)]
    pe_noapte = q.assign(v=y, k1=cheie[0], k2=cheie[1]).groupby(["k1", "k2"]).v
    simplu = np.nan_to_num(((pe_noapte.transform("sum") - y) / (pe_noapte.transform("count") - 1).clip(lower=1)).to_numpy()) * scara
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
    (a.iesire / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    print(json.dumps({k: meta[k] for k in ("largire_interval", "evaluare_nopti_nevazute")}, ensure_ascii=False, indent=2))
    print(f"Salvat in {a.iesire}")


if __name__ == "__main__":
    main()
