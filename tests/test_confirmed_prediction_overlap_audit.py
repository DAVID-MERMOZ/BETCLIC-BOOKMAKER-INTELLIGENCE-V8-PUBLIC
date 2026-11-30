import sqlite3
import tempfile
import unittest
from pathlib import Path

from confirmed_prediction_overlap_audit import build_audit


class ConfirmedPredictionOverlapAuditTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Path(self.tmp.name) / "test.db"
        with sqlite3.connect(self.db) as conn:
            conn.executescript("""
                CREATE TABLE validated_match_links (
                    betclic_match_id TEXT, home_score INTEGER, away_score INTEGER,
                    validation_status TEXT
                );
                CREATE TABLE prediction_history (
                    match_id TEXT, generated_at_utc TEXT, kickoff_utc TEXT,
                    prob_home REAL, prob_draw REAL, prob_away REAL,
                    actual_outcome TEXT, actual_home_score INTEGER, actual_away_score INTEGER
                );
            """)

    def tearDown(self):
        self.tmp.cleanup()

    def test_overlap_and_prematch_eligibility_are_aggregate_only(self):
        with sqlite3.connect(self.db) as conn:
            conn.executemany(
                "INSERT INTO validated_match_links VALUES (?, ?, ?, ?)",
                [("m1", 2, 0, "CONFIRMED"), ("m2", 1, 1, "CONFIRMED"),
                 ("m3", 0, 1, "PENDING"), ("m1", 2, 0, "CONFIRMED")],
            )
            conn.executemany(
                "INSERT INTO prediction_history VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [("m1", "2026-11-01T10:00:00Z", "2026-11-01T12:00:00Z",
                  .5, .3, .2, "HOME", 2, 0),
                 ("m1", "2026-11-01T11:00:00Z", "2026-11-01T12:00:00Z",
                  .5, .3, .2, None, None, None),
                 ("m2", "2026-11-01T13:00:00Z", "2026-11-01T12:00:00Z",
                  .4, .3, .3, None, None, None)],
            )
            result = build_audit(conn)
        self.assertEqual(result["confirmed_link_rows"], 3)
        self.assertEqual(result["confirmed_match_ids"], 2)
        self.assertEqual(result["confirmed_match_ids_with_prediction"], 2)
        self.assertEqual(result["prediction_snapshots_on_confirmed_ids"], 3)
        self.assertEqual(result["already_evaluated_snapshots"], 1)
        self.assertEqual(result["pending_snapshots_on_confirmed_ids"], 2)
        self.assertEqual(result["strictly_prematch_valid_probability_snapshots"], 2)
        self.assertEqual(result["confirmed_ids_without_prediction"], 0)
        self.assertNotIn("m1", str(result))

    def test_conflicting_confirmed_scores_are_counted(self):
        with sqlite3.connect(self.db) as conn:
            conn.executemany(
                "INSERT INTO validated_match_links VALUES (?, ?, ?, 'CONFIRMED')",
                [("m1", 2, 0), ("m1", 0, 2)],
            )
            result = build_audit(conn)
        self.assertEqual(result["conflicting_score_match_ids"], 1)
        self.assertEqual(result["confirmed_match_ids"], 1)
        self.assertEqual(result["non_conflicting_confirmed_match_ids"], 0)
        self.assertEqual(result["prediction_snapshots_on_confirmed_ids"], 0)
        self.assertEqual(result["confirmed_match_ids_with_prediction"], 0)
        self.assertEqual(result["confirmed_ids_without_prediction"], 0)
        self.assertEqual(result["audit_status"], "OK")

    def test_missing_tables_are_reported_as_unavailable_not_zero(self):
        with sqlite3.connect(":memory:") as conn:
            result = build_audit(conn)
        self.assertEqual(result["audit_status"], "TABLES_MISSING")
        self.assertIsNone(result["confirmed_link_rows"])
        self.assertIsNone(result["confirmed_match_ids"])
        self.assertIsNone(result["non_conflicting_confirmed_match_ids"])
        self.assertIsNone(result["prediction_snapshots_on_confirmed_ids"])

    def test_missing_prediction_table_is_reported_as_unavailable(self):
        with sqlite3.connect(":memory:") as conn:
            conn.execute("""
                CREATE TABLE validated_match_links (
                    betclic_match_id TEXT, home_score INTEGER, away_score INTEGER,
                    validation_status TEXT
                )
            """)
            result = build_audit(conn)
        self.assertEqual(result["audit_status"], "TABLES_MISSING")
        self.assertIsNone(result["confirmed_match_ids"])


if __name__ == "__main__":
    unittest.main()
