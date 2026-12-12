from datetime import datetime, timezone
import unittest

from beacon.alerts import AlertEngine, AlertRule, DensityObservation
from beacon.wire import build_alert, team_plan_payload


def observation(seconds: float, density: float, simulated: bool = True) -> DensityObservation:
    return DensityObservation(
        zone_id="test_zone",
        density_per_m2=density,
        sampled_at=seconds,
        timestamp=datetime.fromtimestamp(seconds, tz=timezone.utc),
        latitude=43.9,
        longitude=28.6,
        simulated=simulated,
    )


class AlertTests(unittest.TestCase):
    def test_sustained_crossing_and_hysteresis(self) -> None:
        engine = AlertEngine(AlertRule())
        for seconds in range(5):
            self.assertIsNone(engine.observe(observation(seconds, 4.5)))
        event = engine.observe(observation(5, 4.5))
        self.assertIsNotNone(event)
        self.assertEqual(event.state, "active")
        self.assertIsNone(engine.observe(observation(6, 4.5)))
        self.assertIsNone(engine.observe(observation(7, 3.75)))
        clear = engine.observe(observation(8, 3.5))
        self.assertIsNotNone(clear)
        self.assertEqual((clear.event_id, clear.state), (event.event_id, "cleared"))
        self.assertIsNone(engine.observe(observation(9, 3.4)))

        payload = build_alert(event)
        self.assertIs(payload["simulated"], True)
        self.assertEqual(payload["crossing_timestamp"], "1970-01-01T00:00:00+00:00")
        legacy = team_plan_payload(payload)
        self.assertEqual(legacy["hotspot_id"], event.event_id)
        self.assertIs(legacy["simulated"], True)
        self.assertTrue(legacy["motiv"].startswith("[SIMULATED]"))

    def test_short_crossing_and_missing_samples_reset_hold(self) -> None:
        engine = AlertEngine(AlertRule())
        for seconds, density in [(0, 4.5), (1, 4.5), (2, 3.9), (3, 4.5), (8, 4.5)]:
            self.assertIsNone(engine.observe(observation(seconds, density)))
        for seconds in range(9, 13):
            self.assertIsNone(engine.observe(observation(seconds, 4.5)))
        event = engine.observe(observation(13, 4.5))
        self.assertIsNotNone(event)
        self.assertEqual(event.crossing.sampled_at, 8)

    def test_simulation_does_not_prime_a_real_crossing(self) -> None:
        engine = AlertEngine(AlertRule())
        for seconds in range(5):
            self.assertIsNone(engine.observe(observation(seconds, 5)))
        self.assertIsNone(engine.observe(observation(5, 5, simulated=False)))
        self.assertIsNotNone(engine.observe(observation(5, 5)))
