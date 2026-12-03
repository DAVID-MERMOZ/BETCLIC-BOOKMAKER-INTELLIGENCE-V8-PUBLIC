import unittest
from datetime import datetime, timedelta, timezone

from calibration_candidate_audit import evaluate_fixed_logistic_walk_forward


class CalibrationRollingAuditTests(unittest.TestCase):
    def test_insufficient_history_is_not_scored(self):
        result = evaluate_fixed_logistic_walk_forward([], initial_train_n=50)
        self.assertEqual(result["status"], "INSUFFICIENT_ROWS")
        self.assertEqual(result["test_n"], 0)

    def test_fixed_calibrator_uses_only_prior_fixtures(self):
        start = datetime(2026, 1, 1, tzinfo=timezone.utc)
        labels = ("HOME", "DRAW", "AWAY")
        rows = []
        for i in range(90):
            outcome = labels[i % 3]
            probs = {
                "HOME": [0.70, 0.15, 0.15],
                "DRAW": [0.15, 0.70, 0.15],
                "AWAY": [0.15, 0.15, 0.70],
            }[outcome]
            rows.append({
                "match_id": f"m-{i}",
                "kickoff": start + timedelta(hours=(49 if i == 50 else i)),
                "outcome": outcome,
                "probs": probs,
            })

        result = evaluate_fixed_logistic_walk_forward(
            rows, initial_train_n=50, batch_size=5
        )
        self.assertEqual(result["status"], "ROLLING_WALK_FORWARD_DIAGNOSTIC_ONLY")
        self.assertEqual(result["test_n"], 39)
        self.assertGreaterEqual(result["folds_n"], 8)
        for fold in result["folds"]:
            self.assertLess(
                datetime.fromisoformat(fold["train_last_kickoff"]),
                datetime.fromisoformat(fold["test_first_kickoff"]),
            )
        self.assertEqual(result["method"], "FIXED_MULTINOMIAL_LOGISTIC_C_0.1")


if __name__ == "__main__":
    unittest.main()
