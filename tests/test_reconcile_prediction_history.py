import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from reconcile_prediction_history import reconcile


class PredictionReconciliationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Path(self.tmp.name) / "history.db"
        with sqlite3.connect(self.db) as conn:
            conn.executescript("""
                CREATE TABLE prediction_history (
                    match_id TEXT, match_name TEXT, kickoff_utc TEXT,
                    actual_outcome TEXT, actual_home_score INTEGER,
                    actual_away_score INTEGER, actual_over_1_5 INTEGER,
                    actual_over_2_5 INTEGER, actual_over_3_5 INTEGER,
                    actual_btts_yes INTEGER, evaluated_at_utc TEXT
                );
                CREATE TABLE matches (
                    match_id TEXT, match_name TEXT, match_date TEXT, sport TEXT
                );
                CREATE TABLE validated_match_links (
                    betclic_match_id TEXT, home_score INTEGER, away_score INTEGER,
                    validation_status TEXT
                );
                INSERT INTO prediction_history VALUES
                    ('archive-1','Arsenal - Chelsea','2026-11-27T20:00:00Z',
                     NULL,NULL,NULL,NULL,NULL,NULL,NULL,NULL);
                INSERT INTO matches VALUES
                    ('canonical-1','Arsenal - Chelsea','2026-11-27T20:00:00Z','football');
                INSERT INTO validated_match_links VALUES
                    ('canonical-1',2,1,'CONFIRMED');
            """)

    def tearDown(self):
        self.tmp.cleanup()

    def test_dry_run_does_not_write(self):
        result = reconcile(self.db, apply=False)
        self.assertEqual(result["uniquely_mapped_prediction_match_ids"], 1)
        self.assertEqual(result["rows_would_be_or_were_evaluated"], 1)
        with sqlite3.connect(self.db) as conn:
            self.assertIsNone(conn.execute(
                "SELECT actual_outcome FROM prediction_history"
            ).fetchone()[0])

    def test_apply_requires_approval_and_evaluates_confirmed_score(self):
        with patch.dict("os.environ", {}, clear=True):
            with self.assertRaises(SystemExit):
                reconcile(self.db, apply=True)
        with patch.dict("os.environ", {"BETCLIC_RECONCILIATION_APPROVED":"YES"}):
            result = reconcile(self.db, apply=True)
        self.assertEqual(result["rows_would_be_or_were_evaluated"], 1)
        with sqlite3.connect(self.db) as conn:
            row = conn.execute("""
                SELECT actual_outcome, actual_home_score, actual_away_score,
                       actual_over_1_5, actual_over_2_5, actual_btts_yes
                FROM prediction_history
            """).fetchone()
        self.assertEqual(row, ("HOME",2,1,1,1,1))

    def test_legacy_confirmed_link_bridges_by_unique_fixture(self):
        with sqlite3.connect(self.db) as conn:
            conn.execute("ALTER TABLE validated_match_links ADD COLUMN betclic_match TEXT")
            conn.execute("ALTER TABLE validated_match_links ADD COLUMN betclic_date TEXT")
            conn.execute("DELETE FROM validated_match_links")
            conn.execute("""
                INSERT INTO validated_match_links
                    (betclic_match_id, home_score, away_score, validation_status,
                     betclic_match, betclic_date)
                VALUES ('legacy-betclic-id', 2, 1, 'CONFIRMED',
                        'Arsenal - Chelsea', '2026-11-27T20:00:00Z')
            """)
        result = reconcile(self.db, apply=False)
        self.assertEqual(result["confirmed_links_bridged_by_unique_fixture"], 1)
        self.assertEqual(result["uniquely_mapped_prediction_match_ids"], 1)
        self.assertEqual(result["rows_would_be_or_were_evaluated"], 1)
        with sqlite3.connect(self.db) as conn:
            self.assertIsNone(conn.execute(
                "SELECT actual_outcome FROM prediction_history"
            ).fetchone()[0])

    def test_existing_but_mismatched_id_is_checked_against_fixture_metadata(self):
        with sqlite3.connect(self.db) as conn:
            conn.execute("ALTER TABLE validated_match_links ADD COLUMN betclic_match TEXT")
            conn.execute("ALTER TABLE validated_match_links ADD COLUMN betclic_date TEXT")
            conn.execute(
                "INSERT INTO matches VALUES ('canonical-other','Liverpool - Man City',"
                "'2026-11-27T20:00:00Z','football')"
            )
            conn.execute("DELETE FROM validated_match_links")
            conn.execute("""
                INSERT INTO validated_match_links
                    (betclic_match_id, home_score, away_score, validation_status,
                     betclic_match, betclic_date)
                VALUES ('canonical-other', 2, 1, 'CONFIRMED',
                        'Arsenal - Chelsea', '2026-11-27T20:00:00Z')
            """)
        result = reconcile(self.db, apply=False)
        self.assertEqual(result["confirmed_links_matched_by_id"], 0)
        self.assertEqual(result["confirmed_links_bridged_by_unique_fixture"], 1)
        self.assertEqual(result["uniquely_mapped_prediction_match_ids"], 1)
        self.assertEqual(result["rows_would_be_or_were_evaluated"], 1)
        with sqlite3.connect(self.db) as conn:
            self.assertIsNone(conn.execute(
                "SELECT actual_outcome FROM prediction_history"
            ).fetchone()[0])

    def test_direct_confirmed_fixture_metadata_matches_without_canonical_row(self):
        with sqlite3.connect(self.db) as conn:
            conn.execute("ALTER TABLE validated_match_links ADD COLUMN betclic_match TEXT")
            conn.execute("ALTER TABLE validated_match_links ADD COLUMN betclic_date TEXT")
            conn.execute("DELETE FROM matches")
            conn.execute("DELETE FROM validated_match_links")
            conn.execute("""
                INSERT INTO validated_match_links
                    (betclic_match_id, home_score, away_score, validation_status,
                     betclic_match, betclic_date)
                VALUES ('confirmed-link-only', 2, 1, 'CONFIRMED',
                        'Arsenal - Chelsea', '2026-11-27T20:00:00Z')
            """)
        result = reconcile(self.db, apply=False)
        self.assertEqual(result["direct_fixture_prediction_match_ids"], 1)
        self.assertEqual(result["uniquely_mapped_prediction_match_ids"], 1)
        self.assertEqual(result["rows_would_be_or_were_evaluated"], 1)

    def test_conflicting_legacy_scores_for_same_fixture_are_excluded(self):
        with sqlite3.connect(self.db) as conn:
            conn.execute("ALTER TABLE validated_match_links ADD COLUMN betclic_match TEXT")
            conn.execute("ALTER TABLE validated_match_links ADD COLUMN betclic_date TEXT")
            conn.execute("DELETE FROM validated_match_links")
            conn.executemany("""
                INSERT INTO validated_match_links
                    (betclic_match_id, home_score, away_score, validation_status,
                     betclic_match, betclic_date)
                VALUES (?, ?, ?, 'CONFIRMED', 'Arsenal - Chelsea',
                        '2026-11-27T20:00:00Z')
            """, [
                ("legacy-id-a", 2, 1),
                ("legacy-id-b", 0, 3),
            ])
        result = reconcile(self.db, apply=False)
        self.assertEqual(result["canonical_matches_with_conflicting_confirmed_scores"], 1)
        self.assertEqual(result["uniquely_mapped_prediction_match_ids"], 0)

    def test_conflicting_confirmed_scores_are_not_used(self):
        with sqlite3.connect(self.db) as conn:
            conn.execute(
                "INSERT INTO validated_match_links VALUES ('canonical-1',0,3,'CONFIRMED')"
            )
        result = reconcile(self.db, apply=False)
        self.assertEqual(result["uniquely_mapped_prediction_match_ids"], 0)
        self.assertEqual(result["no_confirmed_score_for_unique_match"], 1)

    def test_multiple_canonical_candidates_are_ambiguous(self):
        with sqlite3.connect(self.db) as conn:
            conn.execute(
                "INSERT INTO matches VALUES ('canonical-2','Arsenal - Chelsea',"
                "'2026-11-27T20:30:00Z','football')"
            )
            conn.execute(
                "INSERT INTO validated_match_links VALUES ('canonical-2',2,1,'CONFIRMED')"
            )
        result = reconcile(self.db, apply=False)
        self.assertEqual(result["uniquely_mapped_prediction_match_ids"], 0)
        self.assertEqual(result["ambiguous_prediction_match_ids"], 1)

    def test_prediction_reversed_from_canonical_fixture_inverts_confirmed_score(self):
        with sqlite3.connect(self.db) as conn:
            conn.execute("UPDATE prediction_history SET match_name='Chelsea - Arsenal'")
        result = reconcile(self.db, apply=False)
        self.assertEqual(result["uniquely_mapped_prediction_match_ids"], 1)
        with patch.dict("os.environ", {"BETCLIC_RECONCILIATION_APPROVED":"YES"}):
            reconcile(self.db, apply=True)
        with sqlite3.connect(self.db) as conn:
            row = conn.execute("""
                SELECT actual_outcome, actual_home_score, actual_away_score
                FROM prediction_history
            """).fetchone()
        self.assertEqual(row, ("AWAY", 1, 2))

    def test_direct_confirmed_fixture_reversed_orientation_inverts_score(self):
        with sqlite3.connect(self.db) as conn:
            conn.execute("UPDATE prediction_history SET match_name='Chelsea - Arsenal'")
            conn.execute("ALTER TABLE validated_match_links ADD COLUMN betclic_match TEXT")
            conn.execute("ALTER TABLE validated_match_links ADD COLUMN betclic_date TEXT")
            conn.execute("DELETE FROM matches")
            conn.execute("DELETE FROM validated_match_links")
            conn.execute("""
                INSERT INTO validated_match_links
                    (betclic_match_id, home_score, away_score, validation_status,
                     betclic_match, betclic_date)
                VALUES ('confirmed-link-only', 2, 1, 'CONFIRMED',
                        'Arsenal - Chelsea', '2026-11-27T20:00:00Z')
            """)
        result = reconcile(self.db, apply=False)
        self.assertEqual(result["direct_fixture_prediction_match_ids"], 1)
        with patch.dict("os.environ", {"BETCLIC_RECONCILIATION_APPROVED":"YES"}):
            reconcile(self.db, apply=True)
        with sqlite3.connect(self.db) as conn:
            row = conn.execute("""
                SELECT actual_outcome, actual_home_score, actual_away_score
                FROM prediction_history
            """).fetchone()
        self.assertEqual(row, ("AWAY", 1, 2))


if __name__ == "__main__":
    unittest.main()
