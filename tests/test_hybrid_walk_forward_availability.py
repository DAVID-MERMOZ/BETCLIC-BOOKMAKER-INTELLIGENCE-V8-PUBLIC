import unittest
from datetime import datetime, timezone

from hybrid_model_experiment import chronological_training_rows


class HybridWalkForwardAvailabilityTests(unittest.TestCase):
    def test_excludes_results_not_available_before_market_snapshot(self):
        rows = [
            {"id": "prior", "kickoff": datetime(2026, 12, 1, 15, tzinfo=timezone.utc)},
            {"id": "embargo_boundary", "kickoff": datetime(2026, 12, 1, 17, tzinfo=timezone.utc)},
            {"id": "same_evening", "kickoff": datetime(2026, 12, 1, 18, tzinfo=timezone.utc)},
            {"id": "same_kickoff", "kickoff": datetime(2026, 12, 1, 20, tzinfo=timezone.utc)},
        ]
        test = {
            "kickoff": datetime(2026, 12, 1, 20, tzinfo=timezone.utc),
            "market_snapshot_utc": "2026-12-01T20:00:00+00:00",
        }
        selected = chronological_training_rows(rows, test)
        self.assertEqual([row["id"] for row in selected], ["prior"])

    def test_uses_three_hour_embargo_when_snapshot_is_missing(self):
        rows = [
            {"id": "before_cutoff", "kickoff": datetime(2026, 12, 1, 15, 59, tzinfo=timezone.utc)},
            {"id": "at_cutoff", "kickoff": datetime(2026, 12, 1, 16, 0, tzinfo=timezone.utc)},
            {"id": "recent_prior", "kickoff": datetime(2026, 12, 1, 18, tzinfo=timezone.utc)},
            {"id": "same_time", "kickoff": datetime(2026, 12, 1, 19, tzinfo=timezone.utc)},
        ]
        test = {"kickoff": datetime(2026, 12, 1, 19, tzinfo=timezone.utc)}
        selected = chronological_training_rows(rows, test)
        self.assertEqual([row["id"] for row in selected], ["before_cutoff"])

    def test_fails_closed_when_both_timestamps_are_missing(self):
        rows = [{"id": "unknown", "kickoff": datetime(2026, 12, 1, 15, tzinfo=timezone.utc)}]
        self.assertEqual(chronological_training_rows(rows, {}), [])


if __name__ == "__main__":
    unittest.main()
