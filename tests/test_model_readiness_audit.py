import sqlite3
import tempfile
import unittest
from pathlib import Path
from model_readiness_audit import (
    audit_model_readiness, MIN_LABELED_MATCHES, MIN_LAUNCH_MATCHES,
    MIN_PRODUCTION_MATCHES,
)

class ModelReadinessAuditTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Path(self.tmp.name) / "audit.db"
        with sqlite3.connect(self.db) as conn:
            conn.executescript("""
                CREATE TABLE matches (
                    match_id TEXT PRIMARY KEY, match_name TEXT, match_date TEXT,
                    sport TEXT, competition_name TEXT
                );
                CREATE TABLE provider_results (
                    provider TEXT, provider_match_id TEXT, utc_date TEXT,
                    home_team TEXT, away_team TEXT, home_score INTEGER,
                    away_score INTEGER, status TEXT
                );
                CREATE TABLE odds_history (
                    match_id TEXT, market_name TEXT, selection_name TEXT,
                    odds REAL, suspended INTEGER, collected_at TEXT
                );
            """)
            self.add_fixture(conn, "m1", "Home FC", "Away FC", "2026-01-01T20:00:00Z", 2, 1)

    def add_fixture(self, conn, mid, home, away, kickoff, hs, aws):
        conn.execute("INSERT INTO matches VALUES (?, ?, ?, 'football', 'Test League')",
                     (mid, f"{home} - {away}", kickoff))
        conn.execute("INSERT INTO provider_results VALUES (?, ?, ?, ?, ?, ?, ?, 'FINISHED')",
                     ("football-data.org", f"p-{mid}", kickoff, home, away, hs, aws))
        conn.executemany("INSERT INTO odds_history VALUES (?,'1X2',?,?,0,?)", [
            (mid, home, 2.0, "2026-01-01T18:00:00Z"),
            (mid, "Draw", 3.0, "2026-01-01T18:00:00Z"),
            (mid, away, 4.0, "2026-01-01T18:00:00Z"),
            (mid, home, 1.5, "2026-01-01T21:00:00Z"),
        ])

    def tearDown(self):
        self.tmp.cleanup()

    def test_default_threshold_is_80_matches(self):
        self.assertEqual(MIN_LABELED_MATCHES, 80)
        self.assertEqual(MIN_LAUNCH_MATCHES, 80)

    def test_production_threshold_remains_200(self):
        self.assertEqual(MIN_PRODUCTION_MATCHES, 200)
        result = audit_model_readiness(self.db, min_labeled_matches=1)
        self.assertEqual(result["status"], "READY_FOR_BASELINE_EXPERIMENTS")
        self.assertEqual(result["launch_status"], "COLLECTING_BELOW_EXPERIMENTAL_LAUNCH_THRESHOLD")
        self.assertEqual(result["production_status"], "ROBUST_VALIDATION_SAMPLE_INSUFFICIENT")

    def test_launch_requires_80_distinct_matches_with_prematch_odds(self):
        with sqlite3.connect(self.db) as conn:
            for i in range(2, 81):
                self.add_fixture(conn, f"m{i}", f"Home{i}", f"Away{i}",
                                 f"2026-01-{(i-1)%28+1:02d}T20:00:00Z", 1, 0)
        result = audit_model_readiness(self.db)
        self.assertEqual(result["labeled_matches"], 80)
        self.assertEqual(result["matches_with_pre_match_odds"], 80)
        self.assertEqual(result["launch_status"], "LAUNCH_ALLOWED_EXPERIMENTAL")
        self.assertEqual(result["production_status"], "ROBUST_VALIDATION_SAMPLE_INSUFFICIENT")

    def test_only_strictly_pre_kickoff_odds_are_counted(self):
        result = audit_model_readiness(self.db, min_labeled_matches=1)
        self.assertEqual(result["labeled_matches"], 1)
        self.assertEqual(result["matches_with_pre_match_odds"], 1)
        self.assertEqual(result["outcomes"], {"HOME": 1})
        self.assertEqual(result["markets"]["1X2"]["matches"], 1)

    def test_deduplicates_same_fixture_from_multiple_providers(self):
        with sqlite3.connect(self.db) as conn:
            conn.execute("INSERT INTO provider_results VALUES (?, ?, ?, ?, ?, ?, ?, 'FINISHED')",
                         ("espn", "espn-m1", "2026-01-01T20:00:00Z", "Home", "Away", 2, 1))
        result = audit_model_readiness(self.db, min_labeled_matches=1)
        self.assertEqual(result["labeled_matches"], 1)
        self.assertEqual(result["provider_result_fixture_candidates"], 1)

    def test_excludes_conflicting_provider_scores(self):
        with sqlite3.connect(self.db) as conn:
            conn.execute("INSERT INTO provider_results VALUES (?, ?, ?, ?, ?, ?, ?, 'FINISHED')",
                         ("sportscore", "ss-m1", "2026-01-01T20:00:00Z", "Home", "Away", 0, 1))
        result = audit_model_readiness(self.db, min_labeled_matches=1)
        self.assertEqual(result["labeled_matches"], 0)
        self.assertEqual(result["matches_with_pre_match_odds"], 0)

    def test_excludes_suspended_and_invalid_prices(self):
        with sqlite3.connect(self.db) as conn:
            conn.execute("INSERT INTO odds_history VALUES ('m1','1X2','Other',1.0,0,'2026-01-01T18:00:00Z')")
            conn.execute("INSERT INTO odds_history VALUES ('m1','1X2','Suspended',2.0,1,'2026-01-01T18:00:00Z')")
        result = audit_model_readiness(self.db, min_labeled_matches=1)
        self.assertEqual(result["markets"]["1X2"]["selections"], 3)

    def test_requires_expected_tables(self):
        with tempfile.TemporaryDirectory() as tmp:
            empty = Path(tmp) / "empty.db"
            sqlite3.connect(empty).close()
            with self.assertRaises(RuntimeError):
                audit_model_readiness(empty)

if __name__ == "__main__":
    unittest.main()
