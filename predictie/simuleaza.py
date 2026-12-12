"""Genereaza nopti SIMULATE care seamana cu scenele din heatmaps/*.json.

    python simuleaza.py --nopti 60

Scrie date-demo/program, date-demo/artisti (formatul din modele-json/) si istoric/istoric-simulat.jsonl.gz:
un snapshot la 10 minute, cu densitatea pe fiecare camera.

Fiecare scena e un tipar (unde stau oamenii + ce parte din ei vad camerele). La orice minut, programul
serii decide cat conteaza fiecare tipar: cine canta si unde, cina, pauzele, ploaia, artificiile, iesirea.
Noaptea de 15 august are programul din scene, deci trece prin ele la orele lor. Regulile pentru celelalte
nopti (cati oameni atrage un artist, cand pleaca lumea) sunt PRESUPUNERI, nu masuratori.
"""
from __future__ import annotations

import argparse
import gzip
import json
from datetime import date, datetime, timedelta

import numpy as np

from comun import AICI, RADACINA, Noapte, incarca_nopti
from geometrie import Harta, citeste_json

ISTORIC = AICI / "istoric" / "istoric-simulat.jsonl.gz"
DEMO = AICI / "date-demo"
REFERINTA = date(2026, 8, 15)
ZILE = ["luni", "marti", "miercuri", "joi", "vineri", "sambata", "duminica"]
TIPARE = {"porti": "1630-deschiderea-portilor", "apus": "1830-apus-pe-plaja", "cina": "2000-ora-cinei", "arena": "2100-headliner-arena",
          "ploaie": "2200-ploaie", "main_stage": "2230-headliner-central-stage", "doua": "2345-doua-concerte", "artificii": "0000-artificii",
          "pauza": "0030-pauza-intre-concerte", "scena_promenada": "0130-dj-set-scena-01", "iesire": "0300-iesirea"}
CHECKIN_FINAL_REF = 91500
PAS_MIN = 10
INERTIE_MIN = 5  # cat de repede se muta lumea


# ---- programul noptilor ----------------------------------------------------------------------
def _program(rng, zi: date, nr: int, plin: bool) -> tuple[dict, list[dict]]:
    """Un timetable + artistii lui."""
    ora = lambda m: (datetime.combine(zi, datetime.min.time()) + timedelta(hours=18, minutes=int(m))).strftime("%H:%M")
    ref = zi == REFERINTA
    if ref:
        sloturi = [("scena_promenada", 0, 60, 45), ("main_stage", 150, 225, 40), ("arena", 165, 225, 94), ("main_stage", 255, 315, 100),
                   ("main_stage", 330, 380, 95), ("arena", 330, 380, 93), ("scena_promenada", 410, 515, 85)]
        deschidere, artificii, sarbatoare, concurent, bilete = -90, 360, True, False, 85280
    else:
        top = rng.uniform(88, 100) if plin else rng.choice([rng.uniform(20, 55), rng.uniform(55, 80), rng.uniform(75, 98)], p=[0.2, 0.35, 0.45])
        sloturi, scena_top = [], rng.choice(["main_stage", "arena", "scena_promenada"], p=[0.65, 0.27, 0.08] if top > 50 else [0.2, 0.3, 0.5])
        start_top = int(rng.integers(12, 26)) * 15  # 21:00 - 00:15
        for scena in ("main_stage", "arena", "scena_promenada"):
            maxim = top * (1 if scena == scena_top else rng.uniform(0.45, 0.98))
            if scena != scena_top and rng.random() < (0.12 if top > 70 else 0.35):
                continue
            t = int(rng.integers(0, 13)) * 15
            while t < 480:
                durata = int(rng.integers(3, 8)) * 15
                if scena == scena_top and t <= start_top < t + durata + 15:
                    t, durata, pop = start_top, int(rng.integers(4, 7)) * 15, top
                    start_top = -1
                else:
                    pop = maxim * rng.uniform(0.3, 0.97 if t > 150 else 0.7)
                sloturi.append((scena, t, min(t + durata, 525), pop))
                t += durata + int(rng.integers(1, 5)) * 15
                if t > 330 and start_top < 0 and rng.random() < 0.4:
                    break
        deschidere = int(rng.choice([-90, -60, 0], p=[0.6, 0.2, 0.2]))
        artificii = 360 if rng.random() < 0.15 else None
        sarbatoare, concurent = bool(rng.random() < 0.07), bool(rng.random() < 0.15)
        forta = sum((s[3] / 100) ** 3 for s in sloturi)
        scor = 1.35 * np.log(forta + 0.05) + 0.9 * (zi.weekday() >= 4) + 0.8 * sarbatoare - 0.4 * concurent - 0.9 + rng.normal(0, 0.35)
        bilete = 88000 / (1 + np.exp(-scor))
        bilete = int(rng.uniform(80000, 88500) if plin else max(bilete, 2500))
    nid = f"n_{nr:02d}"
    pe_30 = float(np.clip(0.35 + 0.5 * bilete / 90000 + rng.normal(0, 0.05), 0.3, 0.9))
    la = {60: pe_30 * 0.6, 30: pe_30, 14: 1 - (1 - pe_30) * rng.uniform(0.65, 0.8), 7: 1 - (1 - pe_30) * rng.uniform(0.4, 0.6), 1: 1}
    top = max(s[3] for s in sloturi)
    artisti, concerte = [], []
    for i, (scena, a, b, pop) in enumerate(sorted(sloturi, key=lambda s: s[1]), 1):
        aid = f"demo_{nid}_{i:02d}"
        artisti.append({"artist_id": aid, "nume": f"Artist demo {nid}/{i}", "corectie_manuala": None, "artist_popularitate": round(pop)})
        concerte.append({"concert_id": f"{nid}_c{i:02d}", "artist_id": aid, "scena": scena, "start": ora(a), "final": ora(b),
                         "slot": "headliner" if pop == top else "co-headliner" if pop > 0.85 * top else "support"})
    program = {"simulat": True, "noapte_id": nid, "data": str(zi), "zi_saptamana": ZILE[zi.weekday()], "sarbatoare": sarbatoare,
               "eveniment": f"Noaptea {nid} (demo)", "deschidere_porti": ora(deschidere), "inchidere": "03:00", "capacitate": 90000,
               "artificii": ora(artificii) if artificii else None,
               "bilete": {"vanzari": [{"zile_inainte": z, "vandute": int(bilete * f)} for z, f in la.items()]},
               "evenimente_concurente": [{"nume": "demo"}] if concurent else [], "concerte": concerte}
    return program, artisti


# ---- oamenii ---------------------------------------------------------------------------------
class Simulator:
    def __init__(self, harta: Harta) -> None:
        self.arie = harta.arie_camera
        scene = {k: citeste_json(RADACINA / "heatmaps" / f"{f}.json") for k, f in TIPARE.items()}
        oameni = {k: harta.medie_camere(harta.vector_celule(s)) * self.arie for k, s in scene.items()}
        self.nume = list(TIPARE)
        self.unde = np.array([oameni[k] / oameni[k].sum() for k in self.nume])
        self.vazuti = np.array([oameni[k].sum() / scene[k]["checkin_total_zi"] for k in self.nume])
        pereche = sorted((datetime.fromisoformat(s["ts"]), s["checkin_total_zi"]) for s in scene.values())
        zero = datetime.combine(REFERINTA, datetime.min.time()) + timedelta(hours=18)
        self.checkin_t = np.array([(t - zero).total_seconds() / 60 for t, _ in pereche])
        self.checkin_f = np.array([c for _, c in pereche]) / CHECKIN_FINAL_REF

    def _ponderi(self, n: Noapte, m: float, ploaie) -> np.ndarray:
        min_ = lambda t: (t - n.zero).total_seconds() / 60
        forta = lambda c: 10 * (c.popularitate / 100) ** 3
        w = dict.fromkeys(self.nume, 0.0)
        w["cina"] += 0.35; w["pauza"] += 0.1; w["apus"] += 0.02  # cand nu se intampla nimic
        w["porti"] = 25 * np.exp(-max(m - min_(n.deschidere), 0) / 18)
        w["apus"] += 5 * (0 <= m <= 70)
        w["cina"] += 7 * (95 <= m <= 145)
        activ = {}
        for c in n.concerte:
            a, b = min_(c.start), min_(c.final)
            if a - 20 <= m <= b:
                activ[c.scena] = max(activ.get(c.scena, 0), forta(c) * min(1, (m - a + 20) / 25))
            elif b < m <= b + 25 and c.scena != "scena_promenada":
                w["pauza"] += 0.6 * forta(c)
        comun = min(activ.get("main_stage", 0), activ.get("arena", 0))
        w["doua"] = 2 * comun
        for s in activ:
            w[s] = activ[s] - (comun if s != "scena_promenada" else 0)
        if n.artificii and -10 <= m - min_(n.artificii) <= 10:
            w["artificii"] = 60
        if ploaie and ploaie[0] <= m <= ploaie[1]:
            w["ploaie"] = 40
        gata = max(min_(c.final) for c in n.concerte)
        if m > gata + 3 or m > min_(n.inchidere) - 12:
            w["iesire"] = 30
        v = np.array([w[k] for k in self.nume])
        return v / v.sum()

    def noapte(self, n: Noapte, rng) -> list[tuple[datetime, np.ndarray]]:
        ref = n.data == REFERINTA
        min_ = lambda t: (t - n.zero).total_seconds() / 60
        a, b = min_(n.deschidere), min_(n.inchidere)
        bilete = min(n.vanzari)[1]
        total = CHECKIN_FINAL_REF if ref else bilete * rng.normal(1.07, 0.02)  # invitati, abonamente
        ploaie = (228, 252) if ref else None
        if not ref and rng.random() < 0.2:
            s = rng.uniform(0, 480)
            ploaie = (s, s + rng.uniform(15, 60))
        varf = min_(max(n.concerte, key=lambda c: c.popularitate).start)
        ritm = 1.0 if ref else float(np.clip((varf - a) / 345, 0.75, 1.2) * rng.normal(1, 0.06))
        gata = min_(max(c.final for c in n.concerte))
        pleaca = 0 if ref else rng.uniform(0, 0.3)  # pleaca dupa headliner, inainte de final
        final_top = min_(max(n.concerte, key=lambda c: c.popularitate).final)
        # obiceiurile serii: unele camere sunt constant mai pline sau mai goale decat in scene
        fix = np.exp(rng.normal(0, 0.02 if ref else 0.12, len(self.arie)))
        zgomot, w, out = np.zeros(len(self.arie)), None, []
        for m in np.arange(a, b + 1):
            tinta = self._ponderi(n, m, ploaie)
            w = tinta if w is None else w + (tinta - w) / INERTIE_MIN
            zgomot = 0.95 * zgomot + rng.normal(0, 0.016, len(self.arie))
            if (m - a) % PAS_MIN:
                continue
            intrati = total * np.interp(a + (m - a) / ritm if ritm else m, self.checkin_t, self.checkin_f)
            plecati = pleaca * (1 - np.exp(-max(m - final_top, 0) / 60))
            ramasi = np.exp(-max(m - gata - 25, 0) / 30)
            parte = (w * self.vazuti) @ self.unde * fix * np.exp(zgomot)
            parte *= (w @ self.vazuti) / parte.sum()
            out.append((n.zero + timedelta(minutes=float(m)), intrati * (1 - plecati) * ramasi * parte / self.arie))
        return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nopti", type=int, default=60)
    ap.add_argument("--samanta", type=int, default=7)
    a = ap.parse_args()
    sezon = [date(2026, 6, 12) + timedelta(days=i) for i in range(94)]
    if not 5 <= a.nopti <= len(sezon):
        raise SystemExit(f"--nopti intre 5 si {len(sezon)}")
    rng = np.random.default_rng(a.samanta)
    alese = sorted({REFERINTA, *rng.choice([z for z in sezon if z != REFERINTA], a.nopti - 1, replace=False).tolist()})
    pline = set(rng.choice([i for i, z in enumerate(alese) if z.weekday() >= 4], max(1, a.nopti // 5), replace=False).tolist())
    program, artisti = [], []
    for i, zi in enumerate(alese):
        p, ar = _program(rng, zi, i + 1, i in pline)
        program.append(p)
        artisti += ar
    for nume, obiecte in (("artisti", artisti), ("program", program)):
        cale = DEMO / nume / f"{nume}.json"
        cale.parent.mkdir(parents=True, exist_ok=True)
        cale.write_text(json.dumps(obiecte, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")

    harta = Harta(citeste_json(RADACINA / "snapshot-heatmap.json"), citeste_json(RADACINA / "locatii" / "locatii.json"))
    sim, nr = Simulator(harta), 0
    ISTORIC.parent.mkdir(exist_ok=True)
    with ISTORIC.open("wb") as brut, gzip.GzipFile(fileobj=brut, mode="wb", mtime=0) as f:
        for n in incarca_nopti(DEMO / "program", DEMO / "artisti"):
            for ts, d in sim.noapte(n, np.random.default_rng([a.samanta, n.data.toordinal()])):
                rand = {"ts": ts.isoformat(timespec="minutes"), "noapte_id": n.id, "simulat": True,
                        "densitate_camere_m2": dict(zip(harta.id_camere, np.round(d, 3).tolist()))}
                f.write((json.dumps(rand) + "\n").encode())
                nr += 1
    print(f"{len(program)} nopti, {nr} snapshot-uri -> {ISTORIC} ({ISTORIC.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
