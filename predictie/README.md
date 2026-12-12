# Predicția aglomerației (LightGBM)

Rulează din folderul `predictie`:

    .venv/Scripts/python server.py --acum 2026-08-15T22:30 --live ../heatmaps   # demo: http://127.0.0.1:8770
    .venv/Scripts/python server.py --program DIR --artisti DIR --live DIR       # ceasul real
    .venv/Scripts/python prezice.py --acum 2026-08-15T22:30 --live ../heatmaps --orizonturi 10 20 30
    .venv/Scripts/python antreneaza.py --randuri ../heatmaps/randuri_referinta.jsonl [alte_nopti.jsonl]
    .venv/Scripts/python teste.py

Instalare pe alt calculator: `python -m venv .venv`, apoi `.venv/Scripts/python -m pip install -r requirements.txt`.

- `--program` și `--artisti` acceptă un fișier sau un folder cu JSON-uri ca în `modele-json/` (obiect sau listă).
- `date-demo/` e reconstruit din `randuri_referinta.jsonl`: orele și popularitatea sunt originale, numele sunt inventate.
- `GET /heatmap?ts=2026-08-15T22:40` sau `?plus=10`; `&geometrie=0` omite poligoanele camerelor.
- `POST /live` primește un snapshot nou de la camere, în formatul `snapshot-heatmap.json`. Se păstrează doar în memorie.
- Scorurile pe nopți nevăzute sunt în `modele/meta.json`.

Modelul e antrenat pe planul de camere din `snapshot_120_camere.json`, iar heatmap-ul folosește planul din
`snapshot-heatmap.json`. La predicțiile din program, totalul de oameni vine din primul, iar împărțirea pe hartă din al doilea.
Împărțirea în interiorul unei camere vine din snapshotul live sau din scenele din `heatmaps/`, nu e învățată.

Meteo nu e folosit încă. Nu se folosesc nici `total_final`, `meteo.real` și `nivel_aglomerare_proiectat`.
