"""Opt-in Chronos-2 forecasts for observed minute-level zone densities."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Literal

MODEL_ID = "amazon/chronos-2"
MODEL_REVISION = "95a9710e2596287d08352589f42634fa5abdf0a7"
MODEL_FILES = {
    "config.json": "ef1143bfdc9c0376d9a056eefca46cb4b1ec3d0ffacd541ff56feb40fb708031",
    "model.safetensors": "ddcda3c7508bf2528087723e98a20707cc04b7f370ae275a9fd88078ddba4f42",
}
HORIZONS = (10, 20, 30)
MINIMUM_HISTORY = 30
_MAXIMUM_HISTORY = 8192
_MINUTE = timedelta(minutes=1)
_SCHEDULE_COLUMNS = ("minutes_to_next_set", "artist_popularity")


@dataclass(frozen=True, slots=True)
class DensityMinute:
    zone_id: str
    timestamp: datetime
    density_per_m2: float
    # Historical covariates should reflect what was known at this observation.
    covariates: Mapping[str, float] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ScheduleMinute:
    zone_id: str
    timestamp: datetime
    known_at: datetime
    covariates: Mapping[str, float]


@dataclass(frozen=True, slots=True)
class ForecastHorizon:
    minutes: int
    target_timestamp: str
    p10: float
    p50: float
    p90: float


@dataclass(frozen=True, slots=True)
class ZoneForecast:
    zone_id: str
    status: Literal["ready", "unavailable"]
    history_minutes: int
    schedule_covariates: tuple[str, ...] = ()
    horizons: tuple[ForecastHorizon, ...] = ()
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class ForecastBatch:
    status: Literal["ready", "partial", "unavailable"]
    as_of: str | None
    input_source: Literal["user_supplied", "simulated", "none"]
    zones: tuple[ZoneForecast, ...]
    reason: str | None = None
    model: str = MODEL_ID
    model_revision: str = MODEL_REVISION


def _utc(timestamp: datetime, *, on_minute: bool = False) -> datetime:
    if timestamp.utcoffset() is None:
        raise ValueError(f"Timestamp must include a timezone: {timestamp.isoformat()}")
    timestamp = timestamp.astimezone(timezone.utc)
    if on_minute and (timestamp.second or timestamp.microsecond):
        raise ValueError(f"Timestamp must be on a minute boundary: {timestamp.isoformat()}")
    return timestamp


def _validate_covariates(covariates: Mapping[str, float]) -> None:
    for name, value in covariates.items():
        if name not in _SCHEDULE_COLUMNS or not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid schedule covariate: {name}={value!r}")


def _known_schedule(
    schedule: Iterable[ScheduleMinute], as_of: datetime,
) -> dict[tuple[str, datetime], ScheduleMinute]:
    known: dict[tuple[str, datetime], ScheduleMinute] = {}
    for row in schedule:
        timestamp = _utc(row.timestamp, on_minute=True)
        published = _utc(row.known_at)
        if not as_of < timestamp <= as_of + HORIZONS[-1] * _MINUTE or published > as_of:
            continue
        _validate_covariates(row.covariates)
        key = (row.zone_id, timestamp)
        previous = known.get(key)
        if previous is not None and published == previous.known_at and row.covariates != previous.covariates:
            raise ValueError(f"Conflicting schedule snapshots for {row.zone_id} at {timestamp.isoformat()}")
        if previous is None or published > previous.known_at:
            known[key] = ScheduleMinute(row.zone_id, timestamp, published, row.covariates)
    return known


class ChronosForecaster:
    """Run independent zone forecasts with a lazily loaded pinned checkpoint."""

    def __init__(self, cache_dir: Path, device: str = "auto") -> None:
        self.cache_dir = cache_dir
        self.device = device
        self._pipeline = None

    def _load_model(self):
        if self._pipeline is not None:
            return self._pipeline
        try:
            import torch
            from chronos import Chronos2Pipeline
            from huggingface_hub import hf_hub_download
        except ImportError as error:
            raise RuntimeError("Install the forecast extra with `uv sync --extra forecast`") from error

        device = self.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        for filename, expected_hash in MODEL_FILES.items():
            path = Path(hf_hub_download(
                repo_id=MODEL_ID,
                revision=MODEL_REVISION,
                filename=filename,
                cache_dir=self.cache_dir / "chronos2" / "hub",
                token=False,
            ))
            with path.open("rb") as file:
                if hashlib.file_digest(file, "sha256").hexdigest() != expected_hash:
                    raise OSError(f"SHA-256 mismatch for {MODEL_ID}/{filename}")
        self._pipeline = Chronos2Pipeline.from_pretrained(
            path.parent, device_map=device, local_files_only=True,
        )
        return self._pipeline

    def _predict(
        self,
        target: Sequence[float],
        past_covariates: Mapping[str, Sequence[float]],
        future_covariates: Mapping[str, Sequence[float]],
    ) -> list[list[float]]:
        model = self._load_model()
        import numpy as np

        quantiles, _ = model.predict_quantiles(
            inputs=[{
                "target": np.asarray(target, dtype=np.float32),
                "past_covariates": {key: np.asarray(values, dtype=np.float32) for key, values in past_covariates.items()},
                "future_covariates": {key: np.asarray(values, dtype=np.float32) for key, values in future_covariates.items()},
            }],
            prediction_length=HORIZONS[-1],
            quantile_levels=[0.1, 0.5, 0.9],
        )
        return quantiles[0][0].tolist()

    def predict(
        self,
        history: Iterable[DensityMinute],
        schedule: Iterable[ScheduleMinute] = (),
        *,
        as_of: datetime | None = None,
        simulated: bool = False,
    ) -> ForecastBatch:
        """Forecast at +10/+20/+30 minutes from the last observed or explicit issue minute."""
        observations = [(row, _utc(row.timestamp, on_minute=True)) for row in history]
        source = "simulated" if simulated else "user_supplied"
        issue_time = _utc(as_of, on_minute=True) if as_of is not None else max(
            (timestamp for _, timestamp in observations), default=None,
        )
        if not observations:
            return ForecastBatch(
                "unavailable", issue_time.isoformat() if issue_time is not None else None, "none", (),
                "Minute-resolution zone history is required. The CroHD demo does not supply festival history.",
            )
        assert issue_time is not None
        zone_rows: dict[str, dict[datetime, DensityMinute]] = defaultdict(dict)
        for row, timestamp in observations:
            if not row.zone_id.strip():
                raise ValueError("History rows require a nonempty zone_id")
            rows = zone_rows[row.zone_id]
            if timestamp > issue_time:
                continue
            if timestamp in rows:
                raise ValueError(f"Duplicate observation for {row.zone_id} at {timestamp.isoformat()}")
            if not math.isfinite(row.density_per_m2) or row.density_per_m2 < 0:
                raise ValueError(f"Invalid density for {row.zone_id} at {timestamp.isoformat()}")
            _validate_covariates(row.covariates)
            rows[timestamp] = row

        known_schedule = _known_schedule(schedule, issue_time)
        results = []
        for zone_id, rows in sorted(zone_rows.items()):
            trailing = []
            timestamp = issue_time
            while timestamp in rows and len(trailing) < _MAXIMUM_HISTORY:
                trailing.append(rows[timestamp])
                timestamp -= _MINUTE
            if len(trailing) < MINIMUM_HISTORY:
                results.append(ZoneForecast(
                    zone_id, "unavailable", len(trailing),
                    reason=f"Requires {MINIMUM_HISTORY} contiguous observations through as_of.",
                ))
                continue
            trailing.reverse()
            future = [
                known_schedule.get((zone_id, issue_time + minute * _MINUTE))
                for minute in range(1, HORIZONS[-1] + 1)
            ]
            past_values = {}
            future_values = {}
            for name in _SCHEDULE_COLUMNS:
                if all(name in row.covariates for row in trailing) and all(
                    row is not None and name in row.covariates for row in future
                ):
                    past_values[name] = [row.covariates[name] for row in trailing]
                    future_values[name] = [row.covariates[name] for row in future if row is not None]

            quantiles = self._predict(
                [row.density_per_m2 for row in trailing], past_values, future_values,
            )
            horizons = []
            for minute in HORIZONS:
                p10, p50, p90 = quantiles[minute - 1]
                if not all(map(math.isfinite, (p10, p50, p90))) or not p10 <= p50 <= p90:
                    break
                horizons.append(ForecastHorizon(
                    minute, (issue_time + minute * _MINUTE).isoformat(),
                    max(0.0, p10), max(0.0, p50), max(0.0, p90),
                ))
            if len(horizons) != len(HORIZONS):
                results.append(ZoneForecast(
                    zone_id, "unavailable", len(trailing), tuple(future_values),
                    reason="Chronos-2 returned invalid or crossed quantiles.",
                ))
                continue
            results.append(ZoneForecast(
                zone_id, "ready", len(trailing), tuple(future_values), tuple(horizons),
            ))

        ready = sum(result.status == "ready" for result in results)
        status = "ready" if ready == len(results) else "partial" if ready else "unavailable"
        return ForecastBatch(status, issue_time.isoformat(), source, tuple(results))


def _csv_rows(path: Path, required: tuple[str, ...]) -> Iterable[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not set(required).issubset(reader.fieldnames or ()):
            raise ValueError(f"{path} requires columns: {', '.join(required)}")
        yield from reader


def _csv_covariates(row: Mapping[str, str]) -> dict[str, float]:
    return {name: float(row[name]) for name in _SCHEDULE_COLUMNS if row.get(name)}


def _history_csv(path: Path) -> Iterable[DensityMinute]:
    for row in _csv_rows(path, ("zone_id", "timestamp", "density_per_m2")):
        yield DensityMinute(
            row["zone_id"], datetime.fromisoformat(row["timestamp"]),
            float(row["density_per_m2"]), _csv_covariates(row),
        )


def _schedule_csv(path: Path) -> Iterable[ScheduleMinute]:
    for row in _csv_rows(path, ("zone_id", "timestamp", "known_at")):
        yield ScheduleMinute(
            row["zone_id"], datetime.fromisoformat(row["timestamp"]),
            datetime.fromisoformat(row["known_at"]), _csv_covariates(row),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history-csv", type=Path)
    parser.add_argument("--future-csv", type=Path)
    parser.add_argument("--as-of", type=datetime.fromisoformat)
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/beacon"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--simulated-input", action="store_true", help="Label synthetic inputs in JSON.")
    args = parser.parse_args()
    if args.future_csv and not args.history_csv:
        parser.error("--future-csv requires --history-csv")
    try:
        result = ChronosForecaster(args.cache_dir, args.device).predict(
            _history_csv(args.history_csv) if args.history_csv else (),
            _schedule_csv(args.future_csv) if args.future_csv else (),
            as_of=args.as_of, simulated=args.simulated_input,
        )
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        parser.exit(1, f"Forecast unavailable: {error}\n")
    print(json.dumps(asdict(result), allow_nan=False))


if __name__ == "__main__":
    main()
