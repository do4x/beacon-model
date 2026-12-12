"""Cod comun: citirea JSON-urilor si calculul coloanelor de intrare.

Antrenarea si predictia folosesc aceleasi nume de coloane. `trasaturi_program` reproduce
coloanele din randuri_referinta.jsonl pornind de la timetable + artisti (vezi teste.py).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from pathlib import Path

import pandas as pd

AICI = Path(__file__).resolve().parent
RADACINA = AICI.parent
DIR_MODELE = AICI / "modele"

SCENE = ("main_stage", "arena", "scena_promenada")
ALIAS_SCENE = {"center_stage": "main_stage", "central_stage": "main_stage", "scena_02": "arena", "scena_01": "scena_promenada"}
ZONE = ("arena", "atractii", "bar_arena", "bar_main", "food_court", "main_stage", "medical", "piata_intrare",
        "plaja", "poarta", "promenada", "scena_promenada", "toalete", "vip")
GENURI = ("electronic", "hip-hop", "manele", "pop", "rock", "trap")
CATEGORII = {"tip_zona": ZONE, "scena_apropiata": SCENE, "scena_headliner": SCENE}

ORA_ZERO = time(18, 0)          # minut_din_seara = 0
CAPACITATE_IMPLICITA = 90000    # procent_capacitate din fisierul de referinta
FEREASTRA_FINAL_MIN = 90        # cat timp dupa concert mai conteaza "concert terminat"
POPULARITATE_IMPLICITA = {"headliner": 85, "co-headliner": 75}  # doar cand artistul lipseste

COL_PROGRAM = ["concert_in_desfasurare", "minute_pana_la_concert", "popularitate_concert", "minute_de_la_final_concert",
               "popularitate_concert_terminat", "minute_pana_la_headliner", "minute_de_la_final_headliner", "concerte_simultane"]
COL_NOAPTE = ["popularitate_headliner", "scena_headliner", "nr_concerte_seara", "forta_lineup",
              "weekend", "sarbatoare", "eveniment_concurent"]
COL_CAMERA = ["tip_zona", "scena_apropiata", "dist_main_stage_m", "dist_arena_m", "dist_scena_promenada_m"]


class DateInvalide(ValueError):
    pass


@dataclass
class Concert:
    scena: str
    start: datetime
    final: datetime
    popularitate: float


@dataclass
class Noapte:
    id: str
    data: date
    deschidere: datetime
    inchidere: datetime
    capacitate: int
    vanzari: list[tuple[int, int]]        # (zile_inainte, vandute)
    concerte: list[Concert]
    sarbatoare: bool
    eveniment_concurent: bool
    nume: str = ""
    avertismente: list[str] = field(default_factory=list)

    @property
    def zero(self) -> datetime:
        return datetime.combine(self.data, ORA_ZERO)


def citeste_obiecte(cale: Path) -> list[dict]:
    """Accepta un fisier .json/.jsonl (obiect sau lista) ori un folder cu astfel de fisiere."""
    cale = Path(cale)
    if cale.is_dir():
        return [o for f in sorted(cale.rglob("*.json*")) if f.suffix in (".json", ".jsonl") for o in citeste_obiecte(f)]
    if not cale.exists():
        raise DateInvalide(f"Nu exista: {cale}")
    text = cale.read_text(encoding="utf-8-sig")
    if cale.suffix == ".jsonl":
        return [json.loads(linie) for linie in text.splitlines() if linie.strip()]
    continut = json.loads(text)
    return continut if isinstance(continut, list) else [continut]


def _moment(text: str, zi: date) -> datetime:
    """'22:00' sau ISO complet. Orele dinainte de pranz apartin zilei urmatoare."""
    if "T" in text:
        return datetime.fromisoformat(text).replace(tzinfo=None)
    ora = time.fromisoformat(text)
    return datetime.combine(zi + timedelta(days=ora < time(12)), ora)


def _popularitate(artist: dict | None) -> float | None:
    if not artist:
        return None
    manual = artist.get("corectie_manuala")
    return manual if isinstance(manual, (int, float)) and not isinstance(manual, bool) else artist.get("artist_popularitate")


def incarca_nopti(program: Path, artisti: Path) -> list[Noapte]:
    dupa_id = {a["artist_id"]: a for a in citeste_obiecte(artisti)}
    nopti: dict[date, Noapte] = {}
    for p in citeste_obiecte(program):
        zi, avert, concerte = date.fromisoformat(p["data"]), [], []
        for c in p["concerte"]:
            scena = ALIAS_SCENE.get(c["scena"], c["scena"])
            if scena not in SCENE:
                avert.append(f"{c['concert_id']}: scena necunoscuta '{c['scena']}', ignorat")
                continue
            pop = _popularitate(dupa_id.get(c["artist_id"]))
            if pop is None:
                pop = POPULARITATE_IMPLICITA.get(c.get("slot"), 50)
                avert.append(f"{c['concert_id']}: fara popularitate pentru {c['artist_id']}, folosesc {pop}")
            start, final = _moment(c["start"], zi), _moment(c["final"], zi)
            if final <= start:
                raise DateInvalide(f"{c['concert_id']}: final inainte de start")
            concerte.append(Concert(scena, start, final, float(pop)))
        if zi in nopti:
            raise DateInvalide(f"Doua programe pentru {zi}: {nopti[zi].id} si {p['noapte_id']}")
        # total_final, meteo.real si nivel_aglomerare_proiectat nu se folosesc: nu se stiu dinainte.
        vanzari = sorted(((v["zile_inainte"], v["vandute"]) for v in p.get("bilete", {}).get("vanzari", [])), reverse=True)
        nopti[zi] = Noapte(p["noapte_id"], zi, _moment(p.get("deschidere_porti", "18:00"), zi), _moment(p.get("inchidere", "03:00"), zi),
                           p.get("capacitate") or CAPACITATE_IMPLICITA, vanzari, concerte, bool(p.get("sarbatoare")),
                           bool(p.get("evenimente_concurente")), p.get("eveniment", ""), avert)
    return [nopti[z] for z in sorted(nopti)]


def bilete_cunoscute(noapte: Noapte, acum: datetime) -> tuple[int, int]:
    """Cea mai noua valoare de vanzari stiuta la momentul `acum`: (zile_inainte, vandute)."""
    ramase = (noapte.data - acum.date()).days
    stiute = [v for v in noapte.vanzari if v[0] >= ramase]
    if not stiute:
        raise DateInvalide(f"{noapte.id}: nu exista vanzari de bilete cunoscute cu {ramase} zile inainte")
    return min(stiute)


def trasaturi_noapte(n: Noapte) -> dict:
    if not n.concerte:
        raise DateInvalide(f"{n.id}: niciun concert in program")
    h = max(n.concerte, key=lambda c: c.popularitate)
    return {"popularitate_headliner": h.popularitate, "scena_headliner": h.scena, "nr_concerte_seara": len(n.concerte),
            "forta_lineup": sum((c.popularitate / 100) ** 3 for c in n.concerte),
            "weekend": n.data.weekday() >= 4, "sarbatoare": n.sarbatoare, "eveniment_concurent": n.eveniment_concurent}


def trasaturi_program(n: Noapte, scena: str, ts: datetime) -> dict:
    """Ce se intampla pe scena data la momentul ts."""
    minute = lambda a, b: (a - b).total_seconds() / 60
    h = max(n.concerte, key=lambda c: c.popularitate)
    aici = sorted((c for c in n.concerte if c.scena == scena), key=lambda c: c.start)
    activ = next((c for c in aici if c.start <= ts <= c.final), None)
    urm = next((c for c in aici if c.start > ts), None)
    gata = max((c for c in aici if c.final < ts), key=lambda c: c.final, default=None)
    if gata and minute(ts, gata.final) > FEREASTRA_FINAL_MIN:
        gata = None
    nan = math.nan
    return {"concert_in_desfasurare": activ is not None,
            "minute_pana_la_concert": minute(urm.start, ts) if urm else nan,
            "popularitate_concert": (activ or urm).popularitate if activ or urm else nan,
            "minute_de_la_final_concert": minute(ts, gata.final) if gata else nan,
            "popularitate_concert_terminat": gata.popularitate if gata else nan,
            "minute_pana_la_headliner": minute(h.start, ts), "minute_de_la_final_headliner": minute(ts, h.final),
            "concerte_simultane": sum(c.start <= ts <= c.final for c in n.concerte)}


def pregateste(df: pd.DataFrame) -> pd.DataFrame:
    """Tipuri identice la antrenare si predictie."""
    out = {}
    for c in df.columns:
        if c in CATEGORII:
            necunoscute = set(df[c].dropna().unique()) - set(CATEGORII[c])
            if necunoscute:
                raise DateInvalide(f"Valori necunoscute in {c}: {sorted(necunoscute)}")
            out[c] = pd.Categorical(df[c], categories=CATEGORII[c])
        else:
            out[c] = df[c].astype(float).to_numpy()
    return pd.DataFrame(out, index=df.index)
