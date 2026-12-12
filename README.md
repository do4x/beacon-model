# Beacon crowd engine

Beacon replays public CroHD video, counts heads with the official ZIP Nano checkpoint, and projects the estimated counts onto a ground grid. It publishes the grid on a local WebSocket. A separate, clearly labeled simulation exercises the alert state machine and measures delivery to a subscribed client.

## Run the demo

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and run from this directory.

```bash
./demo.sh
```

The first run installs the locked Python 3.11 dependencies and downloads about 189 MB of video, labels, ZIP source, and weights. Downloads are verified and cached in `.cache/beacon/`. Use `./demo.sh --prepare-only` to prime the cache before the pitch. Once prepared, the demo runs without reaching out for data or weights. `--device auto` selects CUDA, Apple MPS, or CPU in that order. Use `--device cpu` to force CPU or `--port 0` to pick a free port.

The default 12-second replay targets two analyzed frames per second, publishes a map immediately and every 10 seconds, and runs an independently timed alert. After streaming, it evaluates 67 fixed frames spanning the whole clip. Use `./demo.sh --replay-seconds 132.6 --map-interval 60` for full-length replay with one-minute map updates. The alert follows the same fast path with either map cadence.

## Webcam count mode

```bash
./demo.sh --webcam --camera 0
```

Allow camera access for your terminal when prompted. The command prints a local headcount estimate about once per second and stops on Ctrl-C. Set `--seconds 10` for a short rehearsal. Frames are processed in memory. Capture pacing and model inference were checked with a replay, and the physical webcam still needs a pitch-room check.

## Optional zone forecasts

```bash
./demo.sh --forecast --history-csv history.csv --future-csv schedule.csv
```

This command returns per-zone P10/P50/P90 at +10, +20, and +30 minutes using the pinned [Chronos-2 checkpoint](https://huggingface.co/amazon/chronos-2/tree/95a9710e2596287d08352589f42634fa5abdf0a7). The forecast extra and approximately 478 MB checkpoint are separate from the core demo. The model was exercised with labeled synthetic histories. CroHD does not provide festival-scale minute histories, so the WebSocket replay keeps forecasts unavailable.

History CSV columns are `zone_id,timestamp,density_per_m2`. Supply at least 30 consecutive one-minute observations for each zone through the issue minute. The default issue minute is the latest timestamp. Set `--as-of` to choose it explicitly. Use offset-qualified observation and forecast-target timestamps on minute boundaries.

The optional schedule CSV uses `zone_id,timestamp,known_at` and one or both of `minutes_to_next_set,artist_popularity`. A covariate is used when it is present in the zone's history and for every minute through +30, with `known_at` no later than the issue time. Otherwise the forecast uses the available complete covariates or density history alone. Pass `--simulated-input` for synthetic CSV files so the output carries `input_source: "simulated"`.

## Measured result

| Check on Apple MPS | Default 67-frame sample | All 3,315 frames |
| --- | ---: | ---: |
| CroHD HT21-02 count MAE | 11.85 people/frame | 10.88 people/frame |
| CroHD HT21-02 count MAPE | 5.98% | 5.49% |
| Simulated threshold crossing to WebSocket receipt | 5.019 s | 5.017 s |

These are observations from local runs. The data source is the official unannotated 960 × 540 HT21-02 replay at 25 FPS, aligned by one-based frame ID to public **training-split** head labels. The sample starts at frame 1 with stride 50 and ends at 3301. The reference counts include nonzero-mark class-1 annotations, including zero-visibility annotations. Other classes include some actual people, which the counter can still count. MAE averages absolute per-frame count errors. MAPE averages absolute per-frame percentage errors over frames with positive ground truth. Both runs had zero exclusions. [CroHD archive and license](https://motchallenge.net/data/Head_Tracking_21/) · [CroHD paper](https://openaccess.thecvf.com/content/CVPR2021/papers/Sundararaman_Tracking_Pedestrian_Heads_in_Dense_Crowd_CVPR_2021_paper.pdf)

The demo grid assumes a 40 m × 25 m rectangle and 5 m cells. It preserves fractional ZIP count mass in the full-frame region, then divides cell counts by cell area. Geometry and alert observations are labeled simulated in the output. The count error comes from real video and labels. Actual festival density and alert thresholds require surveyed geometry and validation with festival footage.

CroHD observations feed the heatmap. The alert exercise injects a simulated 4.5 people/m² observation upstream of the alert state machine. Observations must stay at or above 4 people/m² for five seconds. The machine clears at or below 3.5 people/m² and resets an unfinished crossing on a stale gap. The timer starts at injection and ends when the WebSocket client receives the activation. The command fails if receipt exceeds ten seconds. These thresholds are demo inputs.

## Integration

| WebSocket path | Payload |
| --- | --- |
| `ws://127.0.0.1:8765/` | English JSON with `type: "heatmap"` and separate `type: "crowd_alert"` events. |
| `ws://127.0.0.1:8765/plan` | Team plan §4.5 heatmap keys and §4.4 hotspot keys on the additive fast-alert envelope. |

Heatmap points are `[latitude, longitude, people_per_square_meter]`. The heatmap includes per-cell expected counts and area, source frame ID, elapsed source-video seconds, and an offset-qualified replay timestamp. Check-in totals are `null` and forecast layers are empty with `forecast_available: false` when unavailable. The alert includes its ID and lifecycle state, the affected cell, observed density and threshold, crossing timestamp, and `simulated: true`. Activation and clear share one event ID. The server binds to loopback and stays open for the replay and alert exercise.

`beacon.counting` returns mass-weighted image samples. `beacon.geometry` accepts metric ground correspondences and exposes cell densities. `beacon.alerts` evaluates timestamped observations independently of map publishing. `beacon.wire` handles JSON and the plan-compatible boundary. The demo leaves the map, staff acknowledgements, VPS deployment, and mobile app to their owners.

## Reproducibility

- CroHD uses the [unannotated HT21-02 MP4](https://motchallenge.net/sequenceVideos/HT21-02-raw.mp4) and [public HT21 labels](https://motchallenge.net/data/HT21Labels.zip). Both hashes and exact sizes are in `beacon/crohd.py`. CroHD is CC BY-NC-SA 3.0 with possible additional terms for third-party sequences.
- The counter uses [ZIP revision `bb52b33`](https://github.com/Yiming-M/ZIP/tree/bb52b33151ed9a5a31d46ef47513b2ceeaf6de29) with the [NWPU Nano release](https://github.com/Yiming-M/ZIP/releases/tag/weights_nwpu) and its `best_mae.pth` checkpoint. Source and weight hashes are in `beacon/counting_assets.py`.
- Run `uv run --locked python -m unittest discover -s tests -v` to check metric math, projection, and alert behavior. Run `./demo.sh --eval-stride 1` to evaluate all available public training frames in the selected sequence.
