import sqlite3
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from market_divergence_learning import (
    CLASSES, apply_market_calibrator, feature_vector,
    fit_market_divergence_calibrator, load_completed_market_forecasts,
    valid_probs,
)


class MarketDivergenceLearningTests(unittest.TestCase):
    def test_probability_validation_and_feature_shape(self):
        self.assertIsNone(valid_probs({"HOME": .7, "DRAW": .2, "AWAY": .2}))
        self.assertEqual(len(feature_vector([.5, .3, .2], [.4, .35, .25])), 6)

    def test_insufficient_paired_history_never_promotes(self):
        rows = [{
            "match_id": str(i),
            "kickoff": datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(days=i),
            "outcome": ("HOME", "DRAW", "AWAY")[i % 3],
            "model_probs": [.5, .3, .2],
            "market_probs": [.4, .35, .25],
        } for i in range(79)]
        fitted = fit_market_divergence_calibrator(rows)
        self.assertIsNone(fitted["model"])
        self.assertEqual(fitted["status"]["status"], "MARKET_DIVERGENCE_WAITING_FOR_HISTORY")

    def test_loader_requires_market_snapshot_before_prediction_and_valid_score(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "history.db"
            with sqlite3.connect(db) as conn:
                conn.execute("""CREATE TABLE prediction_history (
                    match_id TEXT, generated_at_utc TEXT, kickoff_utc TEXT,
                    market_snapshot_utc TEXT, model_raw_prob_home REAL,
                    model_raw_prob_draw REAL, model_raw_prob_away REAL,
                    market_prob_home REAL, market_prob_draw REAL, market_prob_away REAL,
                    actual_outcome TEXT, actual_home_score INTEGER,
                    actual_away_score INTEGER, market_status TEXT
                )""")
                start = datetime(2026, 1, 1, tzinfo=timezone.utc)
                conn.execute("INSERT INTO prediction_history VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (
                    "good", (start + timedelta(hours=1)).isoformat(),
                    (start + timedelta(hours=3)).isoformat(), start.isoformat(),
                    .6, .2, .2, .5, .3, .2, "HOME", 2, 0, "AVAILABLE"))
                conn.execute("INSERT INTO prediction_history VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (
                    "late-market", (start + timedelta(hours=1)).isoformat(),
                    (start + timedelta(hours=3)).isoformat(),
                    (start + timedelta(hours=2)).isoformat(),
                    .6, .2, .2, .5, .3, .2, "HOME", 2, 0, "AVAILABLE"))
                conn.execute("INSERT INTO prediction_history VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (
                    "wrong-score", (start + timedelta(hours=1)).isoformat(),
                    (start + timedelta(hours=3)).isoformat(), start.isoformat(),
                    .6, .2, .2, .5, .3, .2, "AWAY", 2, 0, "AVAILABLE"))
                conn.execute("INSERT INTO prediction_history VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (
                    "stale-market", (start + timedelta(hours=4)).isoformat(),
                    (start + timedelta(hours=5)).isoformat(), start.isoformat(),
                    .6, .2, .2, .5, .3, .2, "HOME", 2, 0, "AVAILABLE"))
            rows = load_completed_market_forecasts(db)
            self.assertEqual([r["match_id"] for r in rows], ["good"])

    def test_disabled_market_calibrator_is_identity(self):
        raw = {"HOME": .5, "DRAW": .3, "AWAY": .2}
        self.assertEqual(apply_market_calibrator(raw, None, {"model": None}), raw)


if __name__ == "__main__":
    unittest.main()
