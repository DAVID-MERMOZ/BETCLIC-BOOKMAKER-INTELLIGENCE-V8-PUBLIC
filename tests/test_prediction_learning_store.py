import csv
import sqlite3
import tempfile
import unittest
from pathlib import Path

from prediction_learning_store import persist_and_evaluate


class FreshLearningStoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.db = root / "learning.db"
        self.source = root / "source.db"
        self.csv = root / "predictions.csv"
        with sqlite3.connect(self.source) as conn:
            conn.execute("""CREATE TABLE validated_match_links (
                betclic_match_id TEXT, home_score INTEGER, away_score INTEGER,
                validation_status TEXT)""")
        with self.csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=[
                "match_id", "match_name", "kickoff_utc", "prediction",
                "prob_home", "prob_draw", "prob_away", "model_status"])
            writer.writeheader()
            writer.writerow({
                "match_id": "fresh-1", "match_name": "Alpha - Beta",
                "kickoff_utc": "2026-11-30T18:00:00+00:00",
                "prediction": "HOME", "prob_home": ".55",
                "prob_draw": ".25", "prob_away": ".20",
                "model_status": "EXPERIMENTAL"})

    def tearDown(self):
        self.tmp.cleanup()

    def test_new_database_starts_empty_then_records_prediction(self):
        result = persist_and_evaluate(self.db, self.csv, self.source,
                                      "run-1", "2026-11-29T10:00:00+00:00")
        self.assertEqual(result["inserted"], 1)
        self.assertEqual(result["total_snapshots"], 1)
        self.assertEqual(result["pending_snapshots"], 1)
        with sqlite3.connect(self.db) as conn:
            self.assertEqual(conn.execute(
                "SELECT COUNT(*) FROM prediction_history").fetchone()[0], 1)

    def test_confirmed_exact_id_result_evaluates_only_new_forecast(self):
        with sqlite3.connect(self.source) as conn:
            conn.execute("INSERT INTO validated_match_links VALUES "
                         "('fresh-1', 2, 0, 'CONFIRMED')")
        result = persist_and_evaluate(self.db, self.csv, self.source,
                                      "run-2", "2026-11-29T10:00:00+00:00")
        self.assertEqual(result["evaluated"], 1)
        with sqlite3.connect(self.db) as conn:
            row = conn.execute("""SELECT actual_outcome, actual_home_score,
                actual_away_score FROM prediction_history""").fetchone()
        self.assertEqual(row, ("HOME", 2, 0))

    def test_unconfirmed_result_is_not_used(self):
        with sqlite3.connect(self.source) as conn:
            conn.execute("INSERT INTO validated_match_links VALUES "
                         "('fresh-1', 2, 0, 'PENDING')")
        result = persist_and_evaluate(self.db, self.csv, self.source,
                                      "run-3", "2026-11-29T10:00:00+00:00")
        self.assertEqual(result["evaluated"], 0)
        self.assertEqual(result["pending_snapshots"], 1)


if __name__ == "__main__":
    unittest.main()
