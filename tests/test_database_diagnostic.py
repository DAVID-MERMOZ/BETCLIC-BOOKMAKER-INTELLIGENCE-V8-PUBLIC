import contextlib
import io
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import database_diagnostic


class DatabaseDiagnosticManualSourceTests(unittest.TestCase):
    def _database(self, root, validated_by, validation_notes):
        db = root / "history.db"
        with sqlite3.connect(db) as conn:
            conn.execute("CREATE TABLE matches (match_id TEXT PRIMARY KEY)")
            conn.execute("INSERT INTO matches VALUES ('betclic-1')")
            conn.execute("""CREATE TABLE odds_history (
                match_id TEXT, collected_at TEXT, market_name TEXT,
                selection_name TEXT, odds REAL, suspended INTEGER
            )""")
            conn.executemany(
                "INSERT INTO odds_history VALUES (?, ?, ?, ?, ?, ?)",
                [
                    ("betclic-1", "2026-12-04T10:00:00+00:00",
                     "1X2", "Home", 2.0, 0),
                    ("betclic-1", "2026-12-04T10:00:00+00:00",
                     "Both Teams to Score", "Yes", 1.7, 0),
                ],
            )
            conn.execute("""CREATE TABLE provider_results (
                provider TEXT, provider_match_id TEXT,
                home_score INTEGER, away_score INTEGER
            )""")
            conn.execute("""CREATE TABLE validated_match_links (
                candidate_id TEXT PRIMARY KEY, betclic_match_id TEXT,
                provider TEXT, provider_match_id TEXT, home_score INTEGER,
                away_score INTEGER, validation_status TEXT, validated_by TEXT,
                validation_notes TEXT
            )""")
            conn.execute("""
                INSERT INTO validated_match_links VALUES
                ('candidate-1', 'betclic-1', 'espn', 'missing-1', 0, 0,
                 'CONFIRMED', ?, ?)
            """, (validated_by, validation_notes))
        return db

    def test_manual_source_link_without_provider_cache_is_accepted_read_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = self._database(
                Path(tmp), "manual_source_review",
                "Source officielle consultée: https://example.org/match",
            )
            output = io.StringIO()
            with patch.object(database_diagnostic, "DB_PATH", db):
                with contextlib.redirect_stdout(output):
                    database_diagnostic.main()
            self.assertIn("Dont validations manuelles sourcées acceptées : 1", output.getvalue())
            self.assertIn("Absences fournisseur non justifiées : 0", output.getvalue())
            self.assertIn("INTEGRITE SQLITE ET LIENS VALIDES : OK", output.getvalue())
            self.assertIn("Marchés BTTS détectés : ['Both Teams to Score']", output.getvalue())
            self.assertIn("Marchés 1X2 détectés : ['1X2']", output.getvalue())

    def test_manual_orphan_link_is_accepted_only_when_anchored_to_prediction(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = self._database(
                Path(tmp), "manual_source_review",
                "Independent sources: https://source-a.test and https://source-b.test",
            )
            with sqlite3.connect(db) as conn:
                conn.execute("""
                    CREATE TABLE prediction_history (
                        match_id TEXT, match_name TEXT, kickoff_utc TEXT
                    )
                """)
                conn.execute("""
                    INSERT INTO prediction_history VALUES (
                        'manual-1', 'Fixture Home - Fixture Away',
                        '2026-12-04T10:00:00Z'
                    )
                """)
                conn.execute("ALTER TABLE validated_match_links ADD COLUMN betclic_match TEXT")
                conn.execute("ALTER TABLE validated_match_links ADD COLUMN betclic_date TEXT")
                conn.execute("""
                    UPDATE validated_match_links
                    SET betclic_match_id='manual-1',
                        betclic_match='Fixture Home - Fixture Away',
                        betclic_date='2026-12-04T10:00:00+00:00'
                """)
            output = io.StringIO()
            with patch.object(database_diagnostic, "DB_PATH", db):
                with contextlib.redirect_stdout(output):
                    database_diagnostic.main()
            report = output.getvalue()
            self.assertIn("Liens sans match canonique dans matches : 1", report)
            self.assertIn(
                "Dont liens manuels sourcés ancrés à une prédiction existante : 1",
                report,
            )
            self.assertIn("Liens sans correspondance canonique ni prédiction : 0", report)
            self.assertIn("INTEGRITE SQLITE ET LIENS VALIDES : OK", report)

    def test_manual_orphan_without_matching_prediction_still_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = self._database(
                Path(tmp), "manual_source_review",
                "Independent sources: https://source-a.test",
            )
            with sqlite3.connect(db) as conn:
                conn.execute("ALTER TABLE validated_match_links ADD COLUMN betclic_match TEXT")
                conn.execute("ALTER TABLE validated_match_links ADD COLUMN betclic_date TEXT")
                conn.execute("""
                    UPDATE validated_match_links
                    SET betclic_match_id='orphan-id',
                        betclic_match='Unmatched Home - Unmatched Away',
                        betclic_date='2026-12-04T10:00:00Z'
                """)
            output = io.StringIO()
            with patch.object(database_diagnostic, "DB_PATH", db):
                with contextlib.redirect_stdout(output):
                    with self.assertRaises(SystemExit) as exc:
                        database_diagnostic.main()
            self.assertEqual(exc.exception.code, 1)
            self.assertIn("Liens sans correspondance canonique ni prédiction : 1", output.getvalue())

    def test_missing_provider_link_without_manual_source_remains_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = self._database(Path(tmp), "human", "")
            output = io.StringIO()
            with patch.object(database_diagnostic, "DB_PATH", db):
                with contextlib.redirect_stdout(output):
                    with self.assertRaises(SystemExit) as exc:
                        database_diagnostic.main()
            self.assertEqual(exc.exception.code, 1)
            self.assertIn("Absences fournisseur non justifiées : 1", output.getvalue())
            self.assertIn("INTEGRITE SQLITE / LIENS VALIDES : ECHEC", output.getvalue())


if __name__ == "__main__":
    unittest.main()
