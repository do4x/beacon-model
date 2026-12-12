"""Server local: calculeaza heatmap-ul cand se misca sliderul.

    python server.py --acum 2026-08-15T22:30 --live ../heatmaps     # demo
    python server.py --program DIR --artisti DIR --live DIR         # ceasul real
    python server.py --live ../heatmaps --live-simulat              # demo: camere simulate la fiecare 10 minute

GET  /stare                         acum, noptile disponibile, limita de zile
GET  /heatmap?ts=2026-08-15T22:40   heatmap la ora exacta (sau ?plus=10); &geometrie=0 fara poligoane
GET  /geometrie                     structurile hartii, o singura data
                                    GET accepta &acum=2026-08-15T22:30 (ceasul celui care intreaba)
POST /live                          un snapshot nou de la camere, formatul snapshot-heatmap.json
"""
# NU are nevoie de istoricul de antrenare. Ajung fisierele mici:
# predictie/modele/, heatmaps/*.json, locatii/locatii.json, snapshot-heatmap.json, timetable + artisti.

from __future__ import annotations

import argparse
import gzip
import json
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

from comun import AICI, DateInvalide
from prezice import MAX_ZILE, Predictor, argumente

MAX_POST = 8 * 1024 * 1024


def fabrica(predictor: Predictor, acum_fix: datetime | None):
    acum = lambda: acum_fix or datetime.now().replace(second=0, microsecond=0)
    pagina = (AICI / "pagina.html").read_bytes()
    geometrie = {"structuri": [{"nume": s["nume"], "tip": s["tip"], "contur": s["contur"]} for s in predictor.locatii["structuri"] if s.get("contur")]}

    class Handler(BaseHTTPRequestHandler):
        def raspunde(self, continut, cod=200, tip="application/json; charset=utf-8"):
            corp = continut if isinstance(continut, bytes) else json.dumps(continut, ensure_ascii=False).encode()
            self.send_response(cod)
            if "gzip" in self.headers.get("Accept-Encoding", "") and len(corp) > 1000:
                corp = gzip.compress(corp, 4)
                self.send_header("Content-Encoding", "gzip")
            self.send_header("Content-Type", tip)
            self.send_header("Content-Length", str(len(corp)))
            self.send_header("Cache-Control", "no-store")
            if self.command == "GET":
                self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(corp)

        def do_GET(self):
            u = urlsplit(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            try:
                t = datetime.fromisoformat(q["acum"]).replace(tzinfo=None, second=0, microsecond=0) if "acum" in q else acum()
                if u.path == "/":
                    self.raspunde(pagina, tip="text/html; charset=utf-8")
                elif u.path == "/stare":
                    iso = lambda d: d.isoformat(timespec="minutes")
                    limita = t + timedelta(days=MAX_ZILE)
                    self.raspunde({"acum": iso(t), "max_zile": MAX_ZILE, "nopti": [
                        {"noapte_id": n.id, "data": str(n.data), "nume": n.nume, "deschidere": iso(max(n.deschidere, t)), "inchidere": iso(min(n.inchidere, limita))}
                        for n in predictor.nopti if n.inchidere >= t and n.deschidere <= limita]})
                elif u.path == "/geometrie":
                    self.raspunde(geometrie)
                elif u.path == "/heatmap":
                    ts = t + timedelta(minutes=int(q["plus"])) if "plus" in q else datetime.fromisoformat(q["ts"])
                    self.raspunde(predictor.heatmap(ts, t, q.get("geometrie") != "0"))
                else:
                    self.raspunde({"eroare": "Nu exista"}, 404)
            except (DateInvalide, ValueError, KeyError, OverflowError) as e:
                self.raspunde({"eroare": f"Lipseste parametrul {e}" if isinstance(e, KeyError) else str(e)}, 400)

        def do_POST(self):
            try:
                lungime = int(self.headers.get("Content-Length", 0))
                if self.path != "/live" or self.headers.get_content_type() != "application/json" or not 0 < lungime <= MAX_POST:
                    self.close_connection = True
                    return self.raspunde({"eroare": "Trimite JSON (max 8 MB) la /live"}, 400)
                ts = predictor.adauga_live(json.loads(self.rfile.read(lungime)))
                self.raspunde({"primit": ts.isoformat(timespec="minutes")})
            except (ValueError, KeyError, TypeError, AttributeError) as e:
                self.raspunde({"eroare": f"Snapshot invalid: {e}"}, 400)

        def log_message(self, *_):
            pass

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    argumente(ap)
    ap.add_argument("--acum", type=datetime.fromisoformat, help="ingheata ceasul (demo)")
    ap.add_argument("--live-simulat", action="store_true", help="demo: umple golurile dintre snapshot-urile din --live")
    ap.add_argument("--port", type=int, default=8770)
    a = ap.parse_args()
    try:
        p = Predictor(a.program, a.artisti, a.live, a.modele)
        if a.live_simulat:
            print(f"DEMO: {p.simuleaza_live()} snapshot-uri SIMULATE intre cele din --live")
    except DateInvalide as e:
        raise SystemExit(f"Eroare: {e}")
    print(f"http://127.0.0.1:{a.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), fabrica(p, a.acum)).serve_forever()


if __name__ == "__main__":
    main()
