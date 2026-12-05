import sqlite3
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from backfill_competition_metadata import (
    extract_competition_name,
    ensure_schema,
    run_backfill,
    select_backfill_rows,
)


class CompetitionMetadataBackfillTests(unittest.TestCase):
    def make_db(self, path):
        with sqlite3.connect(path) as conn:
            conn.execute("""
                CREATE TABLE matches (
                    match_id TEXT PRIMARY KEY,
                    match_name TEXT,
                    match_date TEXT,
                    competition_name TEXT
                )
            """)
            conn.executemany(
                "INSERT INTO matches VALUES (?, ?, ?, ?)",
                [
                    ("1", "Home A - Away A", "2026-11-20T12:00:00Z", None),
                    ("2", "Home B - Away B", "2026-11-21T12:00:00Z", ""),
                    ("3", "Home C - Away C", "2026-11-22T12:00:00Z", "Premier League"),
                ],
            )

    def test_extracts_explicit_string_and_nested_competition_names(self):
        self.assertEqual(extract_competition_name({"competition": "J1 League"}), "J1 League")
        self.assertEqual(
            extract_competition_name({"competition": {"name": "A-League"}}),
            "A-League",
        )
        self.assertEqual(
            extract_competition_name(SimpleNamespace(competition=SimpleNamespace(name="Bundesliga"))),
            "Bundesliga",
        )
        self.assertIsNone(extract_competition_name({"home_team": "A", "away_team": "B"}))

    def test_selects_only_missing_and_retryable_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "test.db"
            self.make_db(db)
            with sqlite3.connect(db) as conn:
                conn.row_factory = sqlite3.Row
                ensure_schema(conn)
                conn.execute(
                    "INSERT INTO match_competition_backfill VALUES (?, ?, ?, ?, ?, ?)",
                    ("1", 1, "SUCCESS", "2026-12-01T00:00:00Z", "", "La Liga"),
                )
                conn.execute(
                    "INSERT INTO match_competition_backfill VALUES (?, ?, ?, ?, ?, ?)",
                    ("2", 3, "EXHAUSTED", "2026-12-02T00:00:00Z", "", ""),
                )
                conn.commit()
                rows = select_backfill_rows(conn, limit=10)
            self.assertEqual([row["match_id"] for row in rows], [])

    def test_fills_only_empty_competition_and_tracks_no_result(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "test.db"
            report = Path(tmp) / "report.json"
            self.make_db(db)

            def fake_fetcher(match_id):
                return "Bundesliga" if str(match_id) == "1" else None

            result = run_backfill(
                db_path=db,
                limit=10,
                apply=True,
                fetcher=fake_fetcher,
                now="2026-12-05T00:00:00+00:00",
                report_path=report,
            )
            with sqlite3.connect(db) as conn:
                values = dict(conn.execute(
                    "SELECT match_id, competition_name FROM matches"
                ).fetchall())
                status = dict(conn.execute(
                    "SELECT match_id, status FROM match_competition_backfill"
                ).fetchall())
            self.assertEqual(values["1"], "Bundesliga")
            self.assertEqual(values["2"], "")
            self.assertEqual(values["3"], "Premier League")
            self.assertEqual(status["1"], "SUCCESS")
            self.assertEqual(status["2"], "NO_COMPETITION")
            self.assertEqual(result["enriched"], 1)
            self.assertEqual(result["no_competition_returned"], 1)
            self.assertEqual(result["missing_after"], 1)
            self.assertTrue(report.exists())

    def test_retries_then_exhausts_unavailable_competition(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "test.db"
            report = Path(tmp) / "report.json"
            self.make_db(db)

            def no_result(_match_id):
                return None

            for n in range(3):
                run_backfill(
                    db_path=db,
                    limit=1,
                    apply=True,
                    fetcher=no_result,
                    now=f"2026-12-0{n+1}T00:00:00+00:00",
                    report_path=report,
                )
            with sqlite3.connect(db) as conn:
                row = conn.execute(
                    "SELECT attempt_count, status FROM match_competition_backfill WHERE match_id='1'"
                ).fetchone()
                selected = select_backfill_rows(conn, limit=10)
            self.assertEqual(row, (3, "EXHAUSTED"))
            self.assertNotIn("1", [item["match_id"] for item in selected])


if __name__ == "__main__":
    unittest.main()
