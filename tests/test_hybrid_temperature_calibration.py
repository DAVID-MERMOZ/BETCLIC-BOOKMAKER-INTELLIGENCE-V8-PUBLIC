import unittest
from datetime import datetime, timezone

from baseline_market_evaluation import CLASSES
from hybrid_model_experiment import (
    MIN_CALIBRATION_HISTORY,
    TEMPERATURE_GRID,
    apply_temperature,
    chronological_calibration_rows,
    fit_temperature,
)


class HybridTemperatureCalibrationTests(unittest.TestCase):
    def test_temperature_scaling_preserves_probability_sum_and_class_order(self):
        probs = {"HOME": 0.70, "DRAW": 0.20, "AWAY": 0.10}
        calibrated = apply_temperature(probs, 1.8)
        self.assertAlmostEqual(sum(calibrated.values()), 1.0, places=12)
        self.assertEqual(max(probs, key=probs.get), max(calibrated, key=calibrated.get))
        self.assertLess(calibrated["HOME"], probs["HOME"])
        self.assertGreater(calibrated["AWAY"], probs["AWAY"])

    def test_temperature_fit_fails_closed_without_minimum_oof_history(self):
        history = [
            {"outcome": "HOME", "probs": {"HOME": 0.6, "DRAW": 0.25, "AWAY": 0.15}}
            for _ in range(MIN_CALIBRATION_HISTORY - 1)
        ]
        self.assertEqual(fit_temperature(history), 1.0)

    def test_temperature_fit_uses_only_supported_grid_values(self):
        history = []
        for i in range(60):
            predicted = CLASSES[i % len(CLASSES)]
            history.append({
                "outcome": predicted,
                "probs": {
                    "HOME": 0.70 if predicted == "HOME" else 0.15,
                    "DRAW": 0.70 if predicted == "DRAW" else 0.15,
                    "AWAY": 0.70 if predicted == "AWAY" else 0.15,
                },
            })
        temperature = fit_temperature(history)
        self.assertIn(temperature, TEMPERATURE_GRID)

    def test_calibration_history_obeys_three_hour_availability_embargo(self):
        prior = [
            {"id": "available", "kickoff": datetime(2026, 12, 1, 15, tzinfo=timezone.utc)},
            {"id": "at_cutoff", "kickoff": datetime(2026, 12, 1, 17, tzinfo=timezone.utc)},
            {"id": "too_recent", "kickoff": datetime(2026, 12, 1, 17, 30, tzinfo=timezone.utc)},
            {"id": "future", "kickoff": datetime(2026, 12, 1, 21, tzinfo=timezone.utc)},
        ]
        test = {
            "kickoff": datetime(2026, 12, 1, 20, tzinfo=timezone.utc),
            "market_snapshot_utc": "2026-12-01T20:00:00+00:00",
        }
        selected = chronological_calibration_rows(prior, test)
        self.assertEqual([row["id"] for row in selected], ["available"])


if __name__ == "__main__":
    unittest.main()
