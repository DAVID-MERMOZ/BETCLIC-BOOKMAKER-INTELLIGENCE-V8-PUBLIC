"""End-to-end regression: the new learning DB feeds guarded feedback only."""
import csv
import sqlite3
import tempfile
import unittest
from pathlib import Path

from prediction_learning_store import persist_and_evaluate
from prediction_feedback_learning import load_completed_forecasts, fit_feedback_calibrator


class LearningPipelineIntegrationTests(unittest.TestCase):
    def test_new_predictions_and_confirmed_results_feed_feedback_store(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            learning_db = root / "betclic_prediction_learning.db"
            canonical_db = root / "betclic_history.db"
            predictions_csv = root / "team_form_predictions.csv"

            with sqlite3.connect(canonical_db) as conn:
                conn.execute("""
                    CREATE TABLE validated_match_links (
                        betclic_match_id TEXT, home_score INTEGER,
                        away_score INTEGER, validation_status TEXT
                    )
                """)
                conn.execute(
                    "INSERT INTO validated_match_links VALUES (?, ?, ?, ?)",
                    ("match-2026-01", 2, 1, "CONFIRMED"),
                )

            with predictions_csv.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=[
                    "match_id", "match_name", "kickoff_utc", "prediction",
                    "prob_home", "prob_draw", "prob_away", "model_status",
                ])
                writer.writeheader()
                writer.writerow({
                    "match_id": "match-2026-01", "match_name": "Alpha - Beta",
                    "kickoff_utc": "2026-11-29T18:00:00+00:00",
                    "prediction": "HOME", "prob_home": "0.55",
                    "prob_draw": "0.25", "prob_away": "0.20",
                    "model_status": "EXPERIMENTAL_NOT_VALIDATED",
                })

            result = persist_and_evaluate(
                learning_db, predictions_csv, canonical_db,
                "workflow-100", "2026-11-29T16:00:00+00:00",
            )
            self.assertEqual(result["inserted"], 1)
            self.assertEqual(result["evaluated"], 1)

            completed = load_completed_forecasts(learning_db)
            self.assertEqual(len(completed), 1)
            self.assertEqual(completed[0]["match_id"], "match-2026-01")
            self.assertEqual(completed[0]["outcome"], "HOME")
            self.assertEqual(completed[0]["probs"], [0.55, 0.25, 0.20])

            fitted = fit_feedback_calibrator(completed)
            self.assertIsNone(fitted["model"])
            self.assertEqual(
                fitted["status"]["status"],
                "FEEDBACK_DISABLED_INSUFFICIENT_HISTORY",
            )

            with sqlite3.connect(canonical_db) as conn:
                self.assertEqual(
                    conn.execute("SELECT COUNT(*) FROM validated_match_links").fetchone()[0],
                    1,
                )
                self.assertEqual(
                    conn.execute(
                        "SELECT COUNT(*) FROM sqlite_master "
                        "WHERE type='table' AND name='prediction_history'"
                    ).fetchone()[0],
                    0,
                )


if __name__ == "__main__":
    unittest.main()
