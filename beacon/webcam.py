"""Estimate the local webcam headcount without saving or streaming video."""

import argparse
import math
import sys
import time
from pathlib import Path

import cv2

from .counting import ZipCounter, load_counter

_REPORT_INTERVAL = 1.0


def run_webcam(camera_index: int, counter: ZipCounter, seconds: float | None = None) -> None:
    unavailable = (
        f"Cannot open camera {camera_index}. Check that it is connected, free, "
        "and allowed in your camera privacy settings."
    )
    try:
        capture = cv2.VideoCapture(camera_index)
    except cv2.error as error:
        raise OSError(unavailable) from error

    try:
        if not capture.isOpened():
            raise OSError(unavailable)
        print(f"Local webcam {camera_index} | {counter.name} on {counter.device} | Ctrl-C to stop", flush=True)
        started = time.monotonic()
        deadline = started + seconds if seconds is not None else math.inf
        next_report = started
        while time.monotonic() < deadline:
            # Keep draining the capture between estimates so counts use recent frames.
            if not capture.grab():
                raise OSError(f"Camera {camera_index} stopped delivering frames")
            now = time.monotonic()
            if now >= deadline:
                break
            if now < next_report:
                continue
            ok, frame = capture.retrieve()
            if not ok or frame is None:
                raise OSError(f"Cannot decode a frame from camera {camera_index}")
            count = counter.predict(frame)[:, 2].sum()
            print(f"Local webcam estimate: {count:.1f} people in frame", flush=True)
            next_report = time.monotonic() + _REPORT_INTERVAL
    finally:
        capture.release()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0, help="local camera index")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--seconds", type=float, help="stop after this many seconds of capture")
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/beacon"))
    args = parser.parse_args(argv)
    if args.camera < 0:
        parser.error("--camera must be a nonnegative index")
    if args.seconds is not None and not 0 < args.seconds < math.inf:
        parser.error("--seconds must be positive and finite")

    try:
        counter = load_counter(args.cache_dir, args.device)
        run_webcam(args.camera, counter, args.seconds)
    except KeyboardInterrupt:
        print("Webcam stopped.", file=sys.stderr, flush=True)
        return 130
    except (OSError, ValueError, RuntimeError, cv2.error) as error:
        print(f"Webcam error: {error}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
