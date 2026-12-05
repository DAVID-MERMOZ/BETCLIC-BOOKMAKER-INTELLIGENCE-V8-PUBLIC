import sqlite3
import tempfile
import unittest
from pathlib import Path

from provider_result_training_dataset import load_provider_result_matches, load_manual_validated_result_rows

class ProviderResultTrainingDatasetTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Path(self.tmp.name) / "provider.db"
        with sqlite3.connect(self.db) as c:
            c.executescript("""
                CREATE TABLE matches (
                    match_id TEXT, match_name TEXT, match_date TEXT, sport TEXT
                );
                CREATE TABLE provider_results (
                    provider TEXT, provider_match_id TEXT, utc_date TEXT,
                    home_team TEXT, away_team TEXT, home_score INTEGER,
                    away_score INTEGER, status TEXT
                );
                CREATE TABLE validated_match_links (
                    candidate_id TEXT PRIMARY KEY, betclic_match_id TEXT NOT NULL,
                    betclic_match TEXT, betclic_date TEXT, provider TEXT NOT NULL,
                    provider_match_id TEXT NOT NULL, home_score INTEGER NOT NULL,
                    away_score INTEGER NOT NULL, validation_status TEXT NOT NULL,
                    validated_by TEXT, validation_notes TEXT,
                    UNIQUE(provider, provider_match_id)
                );
            """)

    def tearDown(self):
        self.tmp.cleanup()

    def add_match(self, c, mid, name, date="2026-11-24T20:00:00Z"):
        c.execute("INSERT INTO matches VALUES (?, ?, ?, 'football')", (mid, name, date))

    def add_result(self, c, provider, pid, home, away, hs, aws,
                   date="2026-11-24T20:00:00Z", status="FINISHED"):
        c.execute("INSERT INTO provider_results VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                  (provider, pid, date, home, away, hs, aws, status))

    def add_manual_link(self, c, mid, name, hs, aws, candidate="manual-1",
                        notes="Source A https://example.com/a ; Source B https://example.com/b",
                        validated_by="manual_source_review", date="2026-11-24T20:00:00Z"):
        c.execute("""INSERT INTO validated_match_links VALUES
            (?, ?, ?, ?, 'espn', ?, ?, ?, 'CONFIRMED', ?, ?)""",
            (candidate, mid, name, date, "provider-" + candidate, hs, aws,
             validated_by, notes))

    def test_unique_ordered_fixture_is_accepted(self):
        with sqlite3.connect(self.db) as c:
            self.add_match(c, "m1", "Brentford FC - Everton")
            self.add_result(c, "espn", "e1", "Brentford", "Everton", 4, 0)
            rows = load_provider_result_matches(c)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["match_id"], "m1")
        self.assertEqual((rows[0]["home_score"], rows[0]["away_score"]), (4, 0))

    def test_exact_source_verified_manual_link_is_included_without_provider_result(self):
        with sqlite3.connect(self.db) as c:
            self.add_match(c, "m1", "Brentford FC - Everton")
            self.add_manual_link(c, "m1", "Brentford FC - Everton", 2, 1)
            rows = load_provider_result_matches(c)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["match_id"], "m1")
        self.assertEqual((rows[0]["home_score"], rows[0]["away_score"]), (2, 1))
        self.assertIn("manual_source_review", rows[0]["providers"])

    def test_manual_link_requires_two_source_urls_and_exact_identity(self):
        with sqlite3.connect(self.db) as c:
            self.add_match(c, "m1", "Brentford FC - Everton")
            self.add_match(c, "m2", "Arsenal - Chelsea")
            self.add_manual_link(c, "m1", "Brentford FC - Everton", 2, 1,
                                 candidate="one-source", notes="https://example.com/a")
            self.add_manual_link(c, "m2", "Wrong Name - Chelsea", 1, 0,
                                 candidate="wrong-name")
            rows = load_manual_validated_result_rows(c)
        self.assertEqual(rows, [])

    def test_conflicting_manual_and_provider_scores_are_excluded(self):
        with sqlite3.connect(self.db) as c:
            self.add_match(c, "m1", "Brentford - Everton")
            self.add_result(c, "espn", "e1", "Brentford", "Everton", 4, 0)
            self.add_manual_link(c, "m1", "Brentford - Everton", 2, 1)
            rows = load_provider_result_matches(c)
        self.assertEqual(rows, [])

    def test_conflicting_manual_source_scores_are_excluded(self):
        with sqlite3.connect(self.db) as c:
            self.add_match(c, "m1", "Brentford - Everton")
            self.add_manual_link(c, "m1", "Brentford - Everton", 2, 1,
                                 candidate="manual-a")
            self.add_manual_link(c, "m1", "Brentford - Everton", 1, 0,
                                 candidate="manual-b")
            rows = load_manual_validated_result_rows(c)
        self.assertEqual(rows, [])

    def test_manual_rows_with_non_source_reviewer_are_excluded(self):
        with sqlite3.connect(self.db) as c:
            self.add_match(c, "m1", "Brentford - Everton")
            self.add_manual_link(c, "m1", "Brentford - Everton", 2, 1,
                                 validated_by="user_authorized_exact_identity_rule")
            rows = load_manual_validated_result_rows(c)
        self.assertEqual(rows, [])

    def test_multiple_sources_with_same_score_count_once(self):
        with sqlite3.connect(self.db) as c:
            self.add_match(c, "m1", "Arsenal - Borussia Dortmund")
            self.add_result(c, "espn", "e1", "Arsenal", "Borussia Dortmund", 1, 1)
            self.add_result(c, "football-data.org", "f1", "Arsenal FC", "Borussia Dortmund", 1, 1)
            rows = load_provider_result_matches(c)
        self.assertEqual(len(rows), 1)
        self.assertEqual(set(rows[0]["providers"]), {"espn", "football-data.org"})

    def test_conflicting_provider_scores_are_excluded(self):
        with sqlite3.connect(self.db) as c:
            self.add_match(c, "m1", "Feyenoord - FC Porto")
            self.add_result(c, "espn", "e1", "Feyenoord", "FC Porto", 0, 1)
            self.add_result(c, "sportscore", "s1", "Feyenoord", "FC Porto", 1, 1)
            rows = load_provider_result_matches(c)
        self.assertEqual(rows, [])

    def test_ambiguous_duplicate_canonical_fixtures_are_excluded(self):
        with sqlite3.connect(self.db) as c:
            self.add_match(c, "m1", "Brentford - Everton")
            self.add_match(c, "m2", "Brentford FC - Everton FC")
            self.add_result(c, "espn", "e1", "Brentford", "Everton", 4, 0)
            rows = load_provider_result_matches(c)
        self.assertEqual(rows, [])

    def test_reversed_home_away_is_not_accepted(self):
        with sqlite3.connect(self.db) as c:
            self.add_match(c, "m1", "Brentford - Everton")
            self.add_result(c, "espn", "e1", "Everton", "Brentford", 0, 4)
            rows = load_provider_result_matches(c)
        self.assertEqual(rows, [])

    def test_wrong_squad_category_is_not_accepted(self):
        with sqlite3.connect(self.db) as c:
            self.add_match(c, "m1", "Arsenal - Chelsea")
            self.add_result(c, "espn", "e1", "Arsenal Women", "Chelsea", 2, 0)
            rows = load_provider_result_matches(c)
        self.assertEqual(rows, [])

    def test_non_finished_or_invalid_score_is_not_accepted(self):
        with sqlite3.connect(self.db) as c:
            self.add_match(c, "m1", "Arsenal - Chelsea")
            self.add_result(c, "espn", "e1", "Arsenal", "Chelsea", 2, 0, status="IN_PLAY")
            rows = load_provider_result_matches(c)
        self.assertEqual(rows, [])

if __name__ == "__main__":
    unittest.main()
