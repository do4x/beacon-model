"""Track sustained local threshold crossings independently of map publishing."""

from dataclasses import dataclass
from datetime import datetime
import math
from uuid import uuid4


@dataclass(frozen=True)
class AlertRule:
    opening_density: float = 4.0
    closing_density: float = 3.5
    hold_seconds: float = 5.0
    max_sample_gap_seconds: float = 1.5

    def __post_init__(self) -> None:
        if not 0 <= self.closing_density < self.opening_density < math.inf:
            raise ValueError("Alert thresholds must be finite and ordered")
        if not 0 < self.hold_seconds < math.inf:
            raise ValueError("Alert hold must be positive and finite")
        if not 0 < self.max_sample_gap_seconds < math.inf:
            raise ValueError("Observation gap must be positive and finite")


@dataclass(frozen=True)
class DensityObservation:
    zone_id: str
    density_per_m2: float
    sampled_at: float
    timestamp: datetime
    latitude: float
    longitude: float
    simulated: bool


@dataclass(frozen=True)
class AlertEvent:
    event_id: str
    state: str
    observation: DensityObservation
    crossing: DensityObservation
    threshold_per_m2: float


@dataclass
class ZoneState:
    last_sample_at: float = -math.inf
    crossing: DensityObservation | None = None
    event_id: str | None = None


class AlertEngine:
    def __init__(self, rule: AlertRule) -> None:
        self.rule = rule
        self.zones: dict[tuple[str, bool], ZoneState] = {}

    def observe(self, observation: DensityObservation) -> AlertEvent | None:
        if not 0 <= observation.density_per_m2 < math.inf:
            raise ValueError("Density must be finite and nonnegative")
        if not math.isfinite(observation.sampled_at):
            raise ValueError("Observation clock must be finite")
        key = (observation.zone_id, observation.simulated)
        zone = self.zones.setdefault(key, ZoneState())
        if observation.sampled_at <= zone.last_sample_at:
            return None
        elapsed = observation.sampled_at - zone.last_sample_at
        zone.last_sample_at = observation.sampled_at

        if zone.event_id is not None:
            if observation.density_per_m2 > self.rule.closing_density:
                return None
            assert zone.crossing is not None
            event = AlertEvent(
                zone.event_id, "cleared", observation, zone.crossing, self.rule.closing_density
            )
            zone.event_id = None
            zone.crossing = None
            return event

        if elapsed > self.rule.max_sample_gap_seconds:
            zone.crossing = None
        if observation.density_per_m2 < self.rule.opening_density:
            zone.crossing = None
            return None
        if zone.crossing is None:
            zone.crossing = observation
        if observation.sampled_at - zone.crossing.sampled_at < self.rule.hold_seconds:
            return None
        zone.event_id = uuid4().hex
        return AlertEvent(zone.event_id, "active", observation, zone.crossing, self.rule.opening_density)
