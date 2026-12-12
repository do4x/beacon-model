import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from beacon.forecast import ChronosForecaster, DensityMinute, ScheduleMinute

_AS_OF = datetime(2026, 12, 12, 17, tzinfo=timezone.utc)
_MINUTE = timedelta(minutes=1)
_COVARIATE = "minutes_to_next_set"


class ForecastTests(unittest.TestCase):
    def setUp(self) -> None:
        self.forecaster = ChronosForecaster(Path(".cache/beacon"))
        self.history = [
            DensityMinute("stage", _AS_OF + offset * _MINUTE, 1.0, {_COVARIATE: 30 - offset})
            for offset in range(-29, 1)
        ]

    def test_missing_and_gapped_history_leave_model_unloaded(self) -> None:
        with patch.object(self.forecaster, "_load_model") as load:
            absent = self.forecaster.predict(())
            gapped = self.forecaster.predict(self.history[:10] + self.history[11:])
        self.assertEqual(absent.status, "unavailable")
        self.assertEqual(absent.input_source, "none")
        self.assertEqual(gapped.status, "unavailable")
        self.assertEqual(gapped.zones[0].history_minutes, 19)
        load.assert_not_called()

    def test_forecast_filters_future_history_and_schedule_revisions(self) -> None:
        future_schedule = [
            ScheduleMinute("stage", _AS_OF + n * _MINUTE, _AS_OF, {_COVARIATE: 30 - n})
            for n in range(1, 31)
        ] + [
            ScheduleMinute("stage", _AS_OF + _MINUTE, _AS_OF + _MINUTE, {_COVARIATE: 60})
        ]
        history = self.history + [DensityMinute("stage", _AS_OF + _MINUTE, 7.0)]
        fixture_quantiles = [[-0.1, n / 30, 2.0] for n in range(1, 31)]
        with patch.object(self.forecaster, "_predict", return_value=fixture_quantiles) as predict:
            result = self.forecaster.predict(history, future_schedule, as_of=_AS_OF, simulated=True)
        targets, past, future = predict.call_args.args
        self.assertEqual(targets, [1.0] * 30)
        self.assertEqual(past[_COVARIATE], list(range(59, 29, -1)))
        self.assertEqual(future[_COVARIATE], list(range(29, -1, -1)))
        self.assertEqual(result.status, "ready")
        self.assertEqual(result.input_source, "simulated")
        self.assertEqual(result.zones[0].schedule_covariates, (_COVARIATE,))
        self.assertEqual([horizon.minutes for horizon in result.zones[0].horizons], [10, 20, 30])
        self.assertEqual([horizon.p50 for horizon in result.zones[0].horizons], [1 / 3, 2 / 3, 1.0])
        self.assertEqual(result.zones[0].horizons[-1].target_timestamp, "2026-12-12T17:30:00+00:00")
        self.assertEqual(result.zones[0].horizons[-1].p10, 0)

    def test_incomplete_covariate_is_omitted_and_bad_quantiles_are_unavailable(self) -> None:
        future_schedule = [
            ScheduleMinute("stage", _AS_OF + n * _MINUTE, _AS_OF, {_COVARIATE: 30 - n})
            for n in range(1, 30)
        ]
        crossed = [[2.0, 1.0, 3.0]] * 30
        with patch.object(self.forecaster, "_predict", return_value=crossed) as predict:
            result = self.forecaster.predict(self.history, future_schedule)
        self.assertEqual(predict.call_args.args[1:], ({}, {}))
        self.assertEqual(result.status, "unavailable")
        self.assertIn("crossed", result.zones[0].reason)
