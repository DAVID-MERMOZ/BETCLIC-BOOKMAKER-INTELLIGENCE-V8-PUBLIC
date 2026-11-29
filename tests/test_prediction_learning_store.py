import csv
import sqlite3
import tempfile
import unittest
from pathlib import Path

from prediction_learning_store import persist_and_evaluate


class PublicForecastArchiveTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.db = root / "learning.db"
        self.source = root / "private_source.db"
        self.csv = root / "predictions.csv"
        with sqlite3.connect(self.source) as conn:
            conn.execute("""CREATE TABLE validated_match_links (
                betclic_match_id TEXT, home_score INTEGER, away_score INTEGER,
                validation_status TEXT)""")
            conn.execute("INSERT INTO validated_match_links VALUES "
                         "('fresh-1', 2, 0, 'CONFIRMED')")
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

    def test_new_database_records_forecast_without_private_result_source(self):
        result = persist_and_evaluate(
            self.db, self.csv, "run-1", "2026-11-29T10:00:00+00:00")
        self.assertEqual(result["inserted"], 1)
        self.assertEqual(result["evaluated"], 0)
        self.assertEqual(result["total_snapshots"], 1)
        self.assertEqual(result["pending_snapshots"], 1)
        self.assertEqual(result["result_source"], "PRIVATE_DB_NOT_READ")
        with sqlite3.connect(self.db) as conn:
            row = conn.execute("""
                SELECT actual_outcome, actual_home_score, actual_away_score
                FROM prediction_history
            """).fetchone()
            tables = {r[0] for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'")}
        self.assertEqual(row, (None, None, None))
        self.assertNotIn("validated_match_links", tables)

    def test_legacy_private_result_rows_are_purged_and_source_is_untouched(self):
        persist_and_evaluate(
            self.db, self.csv, "run-2", "2026-11-29T10:00:00+00:00")
        with sqlite3.connect(self.db) as conn:
            conn.execute("""CREATE TABLE validated_match_links (
                betclic_match_id TEXT, home_score INTEGER, away_score INTEGER,
                validation_status TEXT)""")
            conn.execute("INSERT INTO validated_match_links VALUES "
                         "('fresh-1', 2, 0, 'CONFIRMED')")
            conn.execute("""
                UPDATE prediction_history
                SET actual_outcome='HOME', actual_home_score=2,
                    actual_away_score=0, evaluated_at_utc='2026-11-29T11:00:00Z'
            """)
        result = persist_and_evaluate(
            self.db, self.csv, "run-2", "2026-11-29T10:00:00+00:00")
        with sqlite3.connect(self.db) as conn:
            tables = {r[0] for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'")}
            row = conn.execute("""
                SELECT actual_outcome, actual_home_score, actual_away_score,
                       evaluated_at_utc
                FROM prediction_history
            """).fetchone()
        with sqlite3.connect(self.source) as conn:
            source_rows = conn.execute(
                "SELECT COUNT(*) FROM validated_match_links").fetchone()[0]
        self.assertEqual(result["evaluated"], 0)
        self.assertNotIn("validated_match_links", tables)
        self.assertEqual(row, (None, None, None, None))
        self.assertEqual(source_rows, 1)


if __name__ == "__main__":
    unittest.main()
