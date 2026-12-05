import unittest
import tempfile
import csv
from pathlib import Path
from datetime import datetime, timedelta, timezone

from baseline_market_evaluation import CLASSES
from hybrid_model_experiment import (
    MIN_CALIBRATION_HISTORY,
    TEMPERATURE_GRID,
    apply_temperature,
    chronological_calibration_rows,
    fit_temperature,
    evaluate_final_holdout,
    paired_bootstrap_loss_differences,
    build_final_holdout_prediction_rows,
    write_final_holdout_predictions,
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


    def _prob_row(self, outcome, confidence):
        others = [label for label in CLASSES if label != outcome]
        return {
            "outcome": outcome,
            "probs": {
                outcome: confidence,
                others[0]: (1.0 - confidence) * 0.6,
                others[1]: (1.0 - confidence) * 0.4,
            },
        }

    def test_paired_bootstrap_confidence_interval_favors_consistently_better_candidate(self):
        outcomes = [CLASSES[i % len(CLASSES)] for i in range(60)]
        candidate = [self._prob_row(outcome, 0.75) for outcome in outcomes]
        baseline = [self._prob_row(outcome, 0.55) for outcome in outcomes]
        result = paired_bootstrap_loss_differences(
            candidate, baseline, n_resamples=300, seed=17
        )
        self.assertTrue(result["available"])
        self.assertEqual(result["n"], 60)
        self.assertLess(result["brier_difference_ci_95"][1], 0)
        self.assertLess(result["log_loss_difference_ci_95"][1], 0)
        self.assertEqual(result["brier_probability_improved"], 1.0)
        self.assertEqual(result["log_loss_probability_improved"], 1.0)

    def test_paired_bootstrap_is_deterministic(self):
        outcomes = [CLASSES[i % len(CLASSES)] for i in range(45)]
        candidate = [self._prob_row(outcome, 0.68) for outcome in outcomes]
        baseline = [self._prob_row(outcome, 0.57) for outcome in outcomes]
        first = paired_bootstrap_loss_differences(candidate, baseline, 250, 42)
        second = paired_bootstrap_loss_differences(candidate, baseline, 250, 42)
        self.assertEqual(first, second)

    def test_private_holdout_audit_rows_have_probabilities_but_no_team_names(self):
        kickoff = datetime(2026, 12, 1, 18, tzinfo=timezone.utc)
        candidate = [{"match_id": "private-id", "kickoff": kickoff,
                      **self._prob_row("HOME", 0.70)}]
        market = [{"match_id": "private-id", "kickoff": kickoff,
                   **self._prob_row("HOME", 0.55)}]
        team = [{"match_id": "private-id", "kickoff": kickoff,
                 **self._prob_row("HOME", 0.60)}]
        rows = build_final_holdout_prediction_rows(candidate, market, team, 0.3)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["match_id"], "private-id")
        self.assertEqual(rows[0]["actual_outcome"], "HOME")
        self.assertIn("hybrid_home", rows[0])
        self.assertFalse(any("team_name" in key for key in rows[0]))

    def test_holdout_audit_csv_is_written_to_requested_private_path(self):
        kickoff = datetime(2026, 12, 1, 18, tzinfo=timezone.utc)
        candidate = [{"match_id": "private-id", "kickoff": kickoff,
                      **self._prob_row("DRAW", 0.7)}]
        market = [{"match_id": "private-id", "kickoff": kickoff,
                   **self._prob_row("DRAW", 0.55)}]
        team = [{"match_id": "private-id", "kickoff": kickoff,
                 **self._prob_row("DRAW", 0.6)}]
        rows = build_final_holdout_prediction_rows(candidate, market, team, 0.4)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "holdout.csv"
            self.assertEqual(write_final_holdout_predictions(rows, path), 1)
            with path.open(encoding="utf-8", newline="") as handle:
                parsed = list(csv.DictReader(handle))
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0]["actual_outcome"], "DRAW")

    def test_final_holdout_selects_weight_before_untouched_later_segment(self):
        outcomes = [CLASSES[i % len(CLASSES)] for i in range(100)]
        market = [self._prob_row(o, 0.55) for o in outcomes]
        team = [self._prob_row(o, 0.60) for o in outcomes]
        predictions = {
            0.2: [self._prob_row(o, 0.65) for o in outcomes],
            0.3: [self._prob_row(o, 0.70) for o in outcomes],
        }
        kickoffs = [datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(hours=i)
                    for i in range(100)]

        result = evaluate_final_holdout(predictions, market, team, kickoffs)

        self.assertEqual(result["selection_n"], 70)
        self.assertEqual(result["holdout_n"], 30)
        self.assertEqual(result["selected_weight"], 0.3)
        self.assertTrue(result["passes_all_gates"])
        self.assertEqual(result["reason"], "FINAL_HOLDOUT_PASSED")

    def test_final_holdout_blocks_weight_that_fails_later_segment(self):
        outcomes = [CLASSES[i % len(CLASSES)] for i in range(100)]
        market = [self._prob_row(o, 0.55) for o in outcomes]
        team = [self._prob_row(o, 0.60) for o in outcomes]
        predictions = {
            0.2: [self._prob_row(o, 0.65) for o in outcomes],
            0.3: [self._prob_row(o, 0.70) for o in outcomes],
        }
        # Make the selected 0.3 blend poor only in the final 30 observations.
        for i in range(70, 100):
            actual = outcomes[i]
            wrong = CLASSES[(i + 1) % len(CLASSES)]
            others = [label for label in CLASSES if label != wrong]
            predictions[0.3][i] = {
                "outcome": actual,
                "probs": {
                    wrong: 0.70,
                    others[0]: 0.18,
                    others[1]: 0.12,
                },
            }
        kickoffs = [datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(hours=i)
                    for i in range(100)]

        result = evaluate_final_holdout(predictions, market, team, kickoffs)

        self.assertEqual(result["selected_weight"], 0.3)
        self.assertFalse(result["passes_all_gates"])
        self.assertEqual(result["reason"], "FINAL_HOLDOUT_FAILED")

    def test_final_holdout_does_not_split_simultaneous_kickoff_group(self):
        outcomes = [CLASSES[i % len(CLASSES)] for i in range(110)]
        market = [self._prob_row(o, 0.55) for o in outcomes]
        team = [self._prob_row(o, 0.60) for o in outcomes]
        predictions = {0.3: [self._prob_row(o, 0.70) for o in outcomes]}
        kickoffs = [datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(hours=i)
                    for i in range(110)]
        kickoffs[77] = kickoffs[76]

        result = evaluate_final_holdout(predictions, market, team, kickoffs)

        self.assertEqual(result["selection_n"], 78)
        self.assertEqual(result["holdout_n"], 32)

    def test_final_holdout_fails_closed_when_sample_is_too_small(self):
        outcomes = [CLASSES[i % len(CLASSES)] for i in range(80)]
        market = [self._prob_row(o, 0.55) for o in outcomes]
        team = [self._prob_row(o, 0.60) for o in outcomes]
        predictions = {0.3: [self._prob_row(o, 0.70) for o in outcomes]}
        kickoffs = [datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(hours=i)
                    for i in range(80)]

        result = evaluate_final_holdout(predictions, market, team, kickoffs)

        self.assertFalse(result["passes_all_gates"])
        self.assertEqual(
            result["reason"], "INSUFFICIENT_SELECTION_OR_FINAL_HOLDOUT_SAMPLE"
        )


if __name__ == "__main__":
    unittest.main()
