"""Reproducible frame-level counts for the public CroHD HT21 training split."""

from __future__ import annotations

import csv
import hashlib
import io
import math
import tempfile
from collections.abc import Generator, Iterable, Mapping
from configparser import ConfigParser
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import cv2
import numpy as np

DEFAULT_SEQUENCE = "HT21-02"
DEFAULT_STRIDE = 50

_LABELS_URL = "https://motchallenge.net/data/HT21Labels.zip"
_LABELS_SHA256 = "824e94f1f94af75321103f12d0fc77eb83bde86abb2422c365c3ab0c53161a96"
_LABELS_BYTES = 53_547_421
_VIDEO_URL = "https://motchallenge.net/sequenceVideos/HT21-02-raw.mp4"
_VIDEO_SHA256 = "52656f0310db9bddb67b9c9cd1936bdc2ae72eb871af1634e5a6355e8c2e3083"
_VIDEO_BYTES = 95_484_118
_VIDEO_SIZE = (960, 540)


@dataclass(frozen=True, slots=True)
class CrohdSequence:
    sequence: str
    video_path: Path
    fps: float
    frame_count: int
    width: int
    height: int
    ground_truth: dict[int, int]

    def sample_frame_ids(self, stride: int = DEFAULT_STRIDE) -> range:
        """Return a fixed uniform sample of one-based frame IDs, starting at frame 1."""
        if stride < 1:
            raise ValueError("CroHD frame stride must be positive")
        return range(1, self.frame_count + 1, stride)

    def read_frame(self, frame_id: int) -> np.ndarray:
        """Read a single unannotated BGR frame by its one-based CroHD ID."""
        with closing(self.iter_frames((frame_id,))) as frames:
            return next(frames)[1]

    def iter_frames(self, frame_ids: Iterable[int]) -> Generator[tuple[int, np.ndarray], None, None]:
        """Decode selected frames using one capture, seeking only across gaps."""
        capture = cv2.VideoCapture(str(self.video_path))
        try:
            if not capture.isOpened():
                raise OSError(f"Cannot open CroHD video: {self.video_path}")
            next_frame_id = 1
            for frame_id in frame_ids:
                if not 1 <= frame_id <= self.frame_count:
                    raise ValueError(f"{self.sequence} has no frame {frame_id}")
                if frame_id != next_frame_id and not capture.set(cv2.CAP_PROP_POS_FRAMES, frame_id - 1):
                    raise OSError(f"Cannot seek to {self.sequence} frame {frame_id}")
                success, frame = capture.read()
                if not success or frame.shape[:2] != (self.height, self.width):
                    raise OSError(f"Cannot decode {self.sequence} frame {frame_id}")
                next_frame_id = frame_id + 1
                yield frame_id, frame
        finally:
            capture.release()


@dataclass(frozen=True, slots=True)
class CountMetrics:
    frames: int
    mae: float
    mape_percent: float | None
    zero_gt_frames: int


def _pinned_download(cache_dir: Path, url: str, expected_bytes: int, sha256: str) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / url.rsplit("/", 1)[-1]
    if path.is_file() and path.stat().st_size == expected_bytes:
        with path.open("rb") as cached:
            if hashlib.file_digest(cached, "sha256").hexdigest() == sha256:
                return path

    digest = hashlib.sha256()
    received = 0
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(dir=cache_dir, prefix=f".{path.name}.", delete=False) as target:
            temp_path = Path(target.name)
            with urlopen(url, timeout=30) as source:
                while chunk := source.read(1024 * 1024):
                    received += len(chunk)
                    if received > expected_bytes:
                        raise OSError(f"CroHD asset exceeds its pinned size: {url}")
                    target.write(chunk)
                    digest.update(chunk)
        if received != expected_bytes or digest.hexdigest() != sha256:
            raise OSError(f"CroHD asset failed its pinned size or SHA-256 check: {url}")
        temp_path.replace(path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
    return path


def _read_ground_truth(archive_path: Path, sequence: str) -> tuple[float, dict[int, int]]:
    root = f"HT21Labels/train/{sequence}"
    with ZipFile(archive_path) as archive:
        metadata = ConfigParser()
        metadata.read_string(archive.read(f"{root}/seqinfo.ini").decode("ascii"))
        sequence_info = metadata["Sequence"]
        counts = dict.fromkeys(range(1, sequence_info.getint("seqLength") + 1), 0)
        with archive.open(f"{root}/gt/gt.txt") as labels, io.TextIOWrapper(labels, encoding="ascii") as rows:
            for row in csv.reader(rows):
                frame_id = int(row[0])
                # TrackEval's pedestrian ground-truth policy uses class 1 and
                # a nonzero mark, including zero-visibility annotations.
                # Some real people have a different class. A raw prediction can include them.
                if int(row[6]) != 0 and int(row[7]) == 1:
                    counts[frame_id] += 1
    return sequence_info.getfloat("frameRate"), counts


def prepare_sequence(cache_dir: Path, sequence: str = DEFAULT_SEQUENCE) -> CrohdSequence:
    """Cache pinned MOTChallenge labels and the smaller, unannotated MP4.

    The MP4 preserves the ordering and timing of the corresponding CroHD
    sequence, with 960 × 540 lossy frames in place of the 1920 × 1080 JPEGs.
    """
    if sequence != DEFAULT_SEQUENCE:
        raise ValueError(f"Only the pinned {DEFAULT_SEQUENCE} CroHD sequence is supported")
    data_dir = cache_dir / "crohd"
    archive_path = _pinned_download(data_dir, _LABELS_URL, _LABELS_BYTES, _LABELS_SHA256)
    video_path = _pinned_download(data_dir, _VIDEO_URL, _VIDEO_BYTES, _VIDEO_SHA256)
    fps, ground_truth = _read_ground_truth(archive_path, sequence)
    capture = cv2.VideoCapture(str(video_path))
    try:
        video_fps = capture.get(cv2.CAP_PROP_FPS)
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if (
            not capture.isOpened()
            or frame_count != len(ground_truth)
            or not math.isclose(video_fps, fps)
            or (width, height) != _VIDEO_SIZE
        ):
            raise ValueError(f"CroHD video metadata does not match the pinned {sequence} sequence")
    finally:
        capture.release()
    return CrohdSequence(sequence, video_path, fps, frame_count, width, height, ground_truth)


def measure_counts(
    predictions: Mapping[int, float],
    ground_truth: Mapping[int, int],
) -> CountMetrics:
    """Measure MAE over predicted frame IDs and MAPE over their positive GT counts."""
    if not predictions:
        raise ValueError("At least one evaluated CroHD frame is required")
    absolute_errors = []
    relative_errors = []
    for frame_id, prediction in predictions.items():
        if frame_id not in ground_truth:
            raise ValueError(f"Missing ground truth for CroHD frame {frame_id}")
        count = ground_truth[frame_id]
        if not math.isfinite(prediction) or prediction < 0 or count < 0:
            raise ValueError(f"Invalid count for CroHD frame {frame_id}")
        absolute_error = abs(prediction - count)
        absolute_errors.append(absolute_error)
        if count:
            relative_errors.append(absolute_error / count)
    frames = len(absolute_errors)
    mape = 100 * math.fsum(relative_errors) / len(relative_errors) if relative_errors else None
    return CountMetrics(frames, math.fsum(absolute_errors) / frames, mape, frames - len(relative_errors))
