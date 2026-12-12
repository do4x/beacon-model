"""Estimate headcounts in a local video file at a fixed sampling rate."""

# NEEDS A LOCAL VIDEO, passed with --video PATH. Our sample .mp4 files (82 MB and 171 MB) are not
# in git, so copy them over separately. Model weights are downloaded on the first run.


import argparse
import csv
import math
import sys
from collections.abc import Generator
from pathlib import Path

import cv2
import numpy as np

from .counting import ZipCounter, load_counter

DEFAULT_SAMPLE_FPS = 1.0
DEFAULT_MAX_SIDE = 1920


def downscale(frame: np.ndarray, max_side: int | None) -> np.ndarray:
    """Shrink a frame so its longer side is at most max_side, keeping aspect ratio."""
    if max_side is None:
        return frame
    height, width = frame.shape[:2]
    longest = max(height, width)
    if longest <= max_side:
        return frame
    scale = max_side / longest
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return cv2.resize(frame, size, interpolation=cv2.INTER_AREA)


def sample_frames(
    video_path: Path, sample_fps: float
) -> Generator[tuple[int, float, np.ndarray], None, None]:
    """Yield (frame index, seconds, BGR frame) about sample_fps times per video second."""
    capture = cv2.VideoCapture(str(video_path))
    try:
        if not capture.isOpened():
            raise OSError(f"Cannot open video {video_path}")
        source_fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(source_fps) or source_fps <= 0:
            raise OSError(f"Video {video_path} does not report a frame rate")
        step = source_fps / sample_fps
        next_sample = 0.0
        index = 0
        # Grab every frame and decode only sampled ones, so seeking quirks in
        # some codecs cannot skip or repeat frames.
        while capture.grab():
            if index >= next_sample - 1e-9:
                ok, frame = capture.retrieve()
                if not ok or frame is None:
                    raise OSError(f"Cannot decode frame {index} of {video_path}")
                yield index, index / source_fps, frame
                next_sample += step
            index += 1
    finally:
        capture.release()


def run_video(
    video_path: Path,
    counter: ZipCounter,
    sample_fps: float = DEFAULT_SAMPLE_FPS,
    max_side: int | None = DEFAULT_MAX_SIDE,
    csv_path: Path | None = None,
) -> list[tuple[int, float, float]]:
    """Count people in sampled frames, print each estimate, and optionally write a CSV."""
    print(f"Video {video_path.name} | {counter.name} on {counter.device}", flush=True)
    results: list[tuple[int, float, float]] = []
    for index, seconds, frame in sample_frames(video_path, sample_fps):
        # Block masses are summed, so resizing changes resolution, not the count scale.
        count = float(counter.predict(downscale(frame, max_side))[:, 2].sum())
        results.append((index, seconds, count))
        print(f"t={seconds:7.2f}s frame {index:6d}: {count:.1f} people", flush=True)

    if not results:
        raise OSError(f"Video {video_path} contains no readable frames")
    counts = [count for _, _, count in results]
    print(
        f"{len(counts)} frames | mean {sum(counts) / len(counts):.1f} | "
        f"min {min(counts):.1f} | max {max(counts):.1f}",
        flush=True,
    )

    if csv_path is not None:
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(("frame_index", "seconds", "estimated_people"))
            writer.writerows((index, f"{seconds:.3f}", f"{count:.2f}") for index, seconds, count in results)
        print(f"Wrote {csv_path}", flush=True)
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True, help="path to a local video file")
    parser.add_argument(
        "--sample-fps", type=float, default=DEFAULT_SAMPLE_FPS, help="frames to count per second of video"
    )
    parser.add_argument(
        "--max-side",
        type=int,
        default=DEFAULT_MAX_SIDE,
        help="downscale so the longer side is at most this many pixels; 0 keeps full size",
    )
    parser.add_argument("--csv", type=Path, help="also write per-frame counts to this CSV file")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/beacon"))
    args = parser.parse_args(argv)
    if not 0 < args.sample_fps < math.inf:
        parser.error("--sample-fps must be positive and finite")
    if args.max_side < 0:
        parser.error("--max-side must be zero or positive")
    if not args.video.is_file():
        parser.error(f"--video {args.video} is not a file")

    try:
        counter = load_counter(args.cache_dir, args.device)
        run_video(args.video, counter, args.sample_fps, args.max_side or None, args.csv)
    except KeyboardInterrupt:
        print("Video stopped.", file=sys.stderr, flush=True)
        return 130
    except (OSError, ValueError, RuntimeError, cv2.error) as error:
        print(f"Video error: {error}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
