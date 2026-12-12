"""Reface timetable + artisti (demo) din randuri_referinta.jsonl, in formatul din modele-json/.

Numele artistilor nu exista in fisier; popularitatea si orele sunt cele originale.
"""
# !!! ARE NEVOIE DE UN FISIER MARE, LOCAL: heatmaps/randuri_referinta.jsonl (~245 MB)
# Se ruleaza doar ca sa refaci date-demo/, care e deja generat.
# Nu e in git (GitHub refuza fisierele peste 100 MB). In git se pune doar arhiva .gz (~6 MB).
# Dupa clonare, din radacina proiectului:  gunzip -k heatmaps/randuri_referinta.jsonl.gz

import json
from datetime import datetime, timedelta

import pandas as pd

from comun import AICI, RADACINA, SCENE

ZILE = ["luni", "marti", "miercuri", "joi", "vineri", "sambata", "duminica"]


def main() -> None:
    d = pd.read_json(RADACINA / "heatmaps" / "randuri_referinta.jsonl", lines=True)
    artisti, program = [], []
    for nid, q in d.groupby("noapte_id"):
        f = q.iloc[0]
        zi = pd.Timestamp(f["data"]).date()
        ora = lambda m: (datetime.combine(zi, datetime.min.time()) + timedelta(hours=18, minutes=int(m))).strftime("%H:%M")
        concerte = []
        for scena in SCENE:
            g = q[q.scena_apropiata == scena].drop_duplicates("minut_din_seara").sort_values("minut_din_seara")
            start, pop = {}, None
            off = g[~g.concert_in_desfasurare]
            for t, m, p in zip(off.minut_din_seara, off.minute_pana_la_concert, off.popularitate_concert):
                if pd.notna(m):
                    start[t + m] = p
            final = sorted({t - m for t, m in zip(g.minut_din_seara, g.minute_de_la_final_concert) if pd.notna(m)})
            for s in sorted(start):
                concerte.append({"scena": scena, "start": s, "final": min(x for x in final if x > s), "pop": start[s]})
        top = max(c["pop"] for c in concerte)
        out = []
        for i, c in enumerate(sorted(concerte, key=lambda c: c["start"]), 1):
            aid = f"demo_{nid}_{i:02d}"
            artisti.append({"artist_id": aid, "nume": f"Artist demo {nid}/{i}", "corectie_manuala": None, "artist_popularitate": int(c["pop"])})
            out.append({"concert_id": f"{nid}_c{i:02d}", "artist_id": aid, "scena": c["scena"], "start": ora(c["start"]),
                        "final": ora(c["final"]), "slot": "headliner" if c["pop"] == top else "support"})
        b = q.drop_duplicates("zile_inainte").sort_values("zile_inainte", ascending=False)
        program.append({
            "reconstruit": True, "noapte_id": nid, "data": str(zi), "zi_saptamana": ZILE[zi.weekday()], "sarbatoare": bool(f.sarbatoare),
            "eveniment": f"Noaptea {nid} (demo)", "tip_seara": f.gen_headliner, "deschidere_porti": "18:00", "inchidere": "03:00", "capacitate": 90000,
            "bilete": {"vanzari": [{"zile_inainte": int(z), "vandute": int(v)} for z, v in zip(b.zile_inainte, b.bilete_vandute_pana_acum)]},
            "evenimente_concurente": [{"nume": "necunoscut"}] if f.eveniment_concurent else [], "concerte": out})
    for nume, obiecte in (("artisti", artisti), ("program", program)):
        cale = AICI / "date-demo" / nume / f"{nume}.json"
        cale.parent.mkdir(parents=True, exist_ok=True)
        cale.write_text(json.dumps(obiecte, ensure_ascii=False, indent=1), encoding="utf-8")
        print(cale, len(obiecte))


if __name__ == "__main__":
    main()
