"""Run the CroHD replay, measure real count error, and verify alert delivery."""

import argparse
import asyncio
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Protocol

import numpy as np
from websockets.asyncio.client import connect
from websockets.asyncio.server import serve

from beacon.alerts import AlertEngine, AlertRule, DensityObservation
from beacon.counting import load_counter, prepare_counter_assets
from beacon.crohd import CrohdSequence, measure_counts, prepare_sequence
from beacon.geometry import CellDensity, GroundGrid, build_demo_grid
from beacon.wire import WebSocketPublisher, build_alert, build_heatmap


DEFAULT_REPLAY_SECONDS = 12
REPLAY_FRAMES_PER_SECOND = 2
SIMULATION_SAMPLE_SECONDS = 0.25
ALERT_DEADLINE_SECONDS = 10.0


class Counter(Protocol):
    name: str
    device: str

    def predict(self, frame_bgr: np.ndarray) -> np.ndarray: ...


async def replay(
    sequence: CrohdSequence,
    counter: Counter,
    grid: GroundGrid,
    first_cells: tuple[CellDensity, ...],
    publisher: WebSocketPublisher,
    map_interval: float,
    replay_seconds: float,
) -> None:
    loop = asyncio.get_running_loop()
    started_at = loop.time()
    last_published_at = started_at
    publisher.publish(
        build_heatmap(first_cells, sequence.sequence, 1, 0.0, datetime.now(timezone.utc), grid.simulated)
    )

    replay_seconds = min(replay_seconds, sequence.frame_count / sequence.fps)
    for step in range(1, math.ceil(replay_seconds * REPLAY_FRAMES_PER_SECOND)):
        video_seconds = step / REPLAY_FRAMES_PER_SECOND
        frame_id = 1 + round(video_seconds * sequence.fps)
        if frame_id > sequence.frame_count:
            break
        await asyncio.sleep(max(0.0, started_at + video_seconds - loop.time()))
        frame = await asyncio.to_thread(sequence.read_frame, frame_id)
        timestamp = datetime.now(timezone.utc)
        cells = grid.project(await asyncio.to_thread(counter.predict, frame))
        now = loop.time()
        if now - last_published_at >= map_interval:
            publisher.publish(
                build_heatmap(
                    cells, sequence.sequence, frame_id, (frame_id - 1) / sequence.fps, timestamp, grid.simulated
                )
            )
            last_published_at = now


async def simulate_alert(
    publisher: WebSocketPublisher,
    cell: CellDensity,
    first_crossing: asyncio.Future[float],
) -> None:
    loop = asyncio.get_running_loop()
    rule = AlertRule()
    engine = AlertEngine(rule)

    def submit(density: float) -> str | None:
        observation = DensityObservation(
            zone_id=cell.cell_id,
            density_per_m2=density,
            sampled_at=loop.time(),
            timestamp=datetime.now(timezone.utc),
            latitude=cell.latitude,
            longitude=cell.longitude,
            simulated=True,
        )
        if density >= rule.opening_density and not first_crossing.done():
            first_crossing.set_result(observation.sampled_at)
        event = engine.observe(observation)
        if event is None:
            return None
        publisher.publish(build_alert(event))
        return event.state

    submit(rule.closing_density - 0.25)
    while submit(rule.opening_density + 0.5) != "active":
        await asyncio.sleep(SIMULATION_SAMPLE_SECONDS)
    await asyncio.sleep(SIMULATION_SAMPLE_SECONDS)
    submit((rule.opening_density + rule.closing_density) / 2)
    await asyncio.sleep(SIMULATION_SAMPLE_SECONDS)
    submit(rule.closing_density - 0.25)


async def verify_replay(
    sequence: CrohdSequence,
    counter: Counter,
    grid: GroundGrid,
    first_cells: tuple[CellDensity, ...],
    port: int,
    map_interval: float,
    replay_seconds: float,
) -> float:
    loop = asyncio.get_running_loop()
    publisher = WebSocketPublisher()
    async with serve(publisher.accept, "127.0.0.1", port) as server:
        actual_port = server.sockets[0].getsockname()[1]
        uri = f"ws://127.0.0.1:{actual_port}"
        print(f"WebSocket: {uri}/ (English) | {uri}/plan (team contract)", flush=True)
        async with connect(f"{uri}/", proxy=None) as client:
            async with asyncio.TaskGroup() as tasks:
                tasks.create_task(replay(sequence, counter, grid, first_cells, publisher, map_interval, replay_seconds))
                first_map = json.loads(await asyncio.wait_for(client.recv(), timeout=10))
                if first_map["type"] != "heatmap" or not first_map["layers"]["current"]:
                    raise RuntimeError("The WebSocket client did not receive a populated CroHD heatmap")
                print(
                    f"WebSocket heatmap received | {sequence.sequence} frame {first_map['source']['frame_id']} | "
                    f"{len(first_map['cells'])} ground cells | estimated count {first_map['estimated_total']:.2f} | "
                    "SIMULATED ground geometry",
                    flush=True,
                )

                first_crossing: asyncio.Future[float] = loop.create_future()
                tasks.create_task(simulate_alert(publisher, first_cells[0], first_crossing))
                crossed_at = await first_crossing
                async with asyncio.timeout_at(crossed_at + ALERT_DEADLINE_SECONDS):
                    while True:
                        message = await client.recv()
                        received_at = loop.time()
                        payload = json.loads(message)
                        if payload.get("type") == "crowd_alert" and payload.get("state") == "active":
                            break
                if payload.get("simulated") is not True:
                    raise RuntimeError("The injected WebSocket alert was missing its simulation label")
                latency = received_at - crossed_at
                if not 0 <= latency <= ALERT_DEADLINE_SECONDS:
                    raise RuntimeError(f"Simulated alert took {latency:.3f} s to reach the WebSocket client")
                print(
                    f"SIMULATED CROWD ALERT received over WebSocket in {latency:.3f} s "
                    f"(limit {ALERT_DEADLINE_SECONDS:g} s) | {payload['zone_id']} | {payload['reason']}",
                    flush=True,
                )
    return latency


def evaluate(sequence: CrohdSequence, counter: Counter, stride: int) -> None:
    frame_ids = sequence.sample_frame_ids(stride)
    predictions: dict[int, float] = {}
    print(f"Measuring real count error over {len(frame_ids)} public labeled frames…", flush=True)
    for frame_id, frame in sequence.iter_frames(frame_ids):
        samples = counter.predict(frame)
        predictions[frame_id] = float(samples[:, 2].sum(dtype=np.float64))
    if len(predictions) != len(frame_ids):
        raise RuntimeError("Decoded evaluation frame count does not match the fixed frame sample")
    metrics = measure_counts(predictions, sequence.ground_truth)
    percent = "undefined (all GT counts are zero)"
    if metrics.mape_percent is not None:
        percent = f"{metrics.mape_percent:.2f}%"
    print(
        f"CroHD measured error | {sequence.sequence} public training split | {counter.name} on {counter.device}\n"
        f"Frames: {metrics.frames} (first ID {frame_ids[0]}, stride {stride}, last ID {frame_ids[-1]})\n"
        f"MAE: {metrics.mae:.2f} people/frame | MAPE: {percent} | zero-GT frames excluded from MAPE: "
        f"{metrics.zero_gt_frames}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/beacon"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--port", type=int, default=8765, help="loopback WebSocket port, or 0 for an available port")
    parser.add_argument("--map-interval", type=float, default=10.0, help="seconds between heatmap snapshots")
    parser.add_argument(
        "--replay-seconds", type=float, default=DEFAULT_REPLAY_SECONDS, help="how much of the source clip to replay"
    )
    parser.add_argument("--eval-stride", type=int, default=50, help="evaluate frame 1 and every Nth frame after it")
    parser.add_argument("--prepare-only", action="store_true", help="download and verify the demo assets")
    args = parser.parse_args()
    if args.eval_stride < 1:
        parser.error("--eval-stride must be positive")
    if not 0 <= args.port <= 65535:
        parser.error("--port must be between 0 and 65535")
    if not 0 < args.map_interval < math.inf:
        parser.error("--map-interval must be positive and finite")
    if not 0 < args.replay_seconds < math.inf:
        parser.error("--replay-seconds must be positive and finite")

    sequence = prepare_sequence(args.cache_dir)
    if args.prepare_only:
        prepare_counter_assets(args.cache_dir)
        print(f"Demo assets verified under {args.cache_dir}", flush=True)
        return

    counter = load_counter(args.cache_dir, args.device)
    first_frame = sequence.read_frame(1)
    height, width = first_frame.shape[:2]
    grid = build_demo_grid(width, height)
    first_cells = grid.project(counter.predict(first_frame))
    print(f"CroHD replay | {sequence.sequence} | {width}×{height} | {counter.name} on {counter.device}", flush=True)
    asyncio.run(verify_replay(sequence, counter, grid, first_cells, args.port, args.map_interval, args.replay_seconds))
    evaluate(sequence, counter, args.eval_stride)


if __name__ == "__main__":
    main()
