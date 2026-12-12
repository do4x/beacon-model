# Predicția aglomerației (LightGBM)

Rulează din folderul `predictie`:

    .venv/Scripts/python server.py --acum 2026-08-15T22:30 --live ../heatmaps   # demo: http://127.0.0.1:8770
    .venv/Scripts/python server.py --live ../heatmaps --live-simulat            # demo cu camere simulate la 10 minute
    .venv/Scripts/python server.py --program DIR --artisti DIR --live DIR       # ceasul real
    .venv/Scripts/python prezice.py --acum 2026-08-15T22:30 --live ../heatmaps --orizonturi 10 20 30
    .venv/Scripts/python simuleaza.py --nopti 60                                # nopți simulate noi
    .venv/Scripts/python antreneaza.py                                          # pe nopțile simulate
    .venv/Scripts/python antreneaza.py --istoric DIR --program DIR --artisti DIR   # pe datele voastre
    .venv/Scripts/python teste.py

Instalare pe alt calculator: `python -m venv .venv`, apoi `.venv/Scripts/python -m pip install -r requirements.txt`.

- `--program` și `--artisti` acceptă un fișier sau un folder cu JSON-uri ca în `modele-json/` (obiect sau listă).
- Timetable-ul acceptă un câmp opțional, `"artificii": "00:00"`. Fără el, modelul nu știe de artificii.
- `GET /heatmap?ts=2026-08-15T22:40` sau `?plus=10`; `&geometrie=0` omite poligoanele camerelor.
- Orice cerere GET accepta `&acum=2026-08-15T22:30`: asa trimite `beacon-app` ceasul lui de demo.
- `POST /live` primește un snapshot nou de la camere, în formatul `snapshot-heatmap.json`. Se păstrează doar în memorie.
- Scorurile pe nopți nevăzute sunt în `modele/meta.json`.

## Datele de antrenare sunt simulate

`simuleaza.py` amestecă cele 11 scene din `heatmaps/` după programul fiecărei seri. Noaptea de 15 august trece prin
scene la orele lor. Restul regulilor (cât public atrage un artist, când pleacă lumea, cât ține ploaia) sunt presupuneri,
deci scorurile arată cât de bine a învățat modelul simulatorul, nu cât de bine ar merge la un festival real.

Planul de camere este cel din `snapshot-heatmap.json`; pentru alt plan trebuie reantrenat.
`heatmaps/randuri_referinta.jsonl(.gz)` nu mai e folosit: numerele lui nu se potrivesc cu scenele.

Meteo nu e folosit încă. Nu se folosesc nici `total_final`, `meteo.real` și `nivel_aglomerare_proiectat`.
