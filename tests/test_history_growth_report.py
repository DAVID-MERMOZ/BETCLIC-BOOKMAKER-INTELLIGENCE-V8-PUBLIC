import sqlite3
import tempfile
import unittest
from pathlib import Path

from history_growth_report import collect_metrics, record_snapshot


class HistoryGrowthReportTests(unittest.TestCase):
    def make_db(self):
        conn = sqlite3.connect(":memory:")
        conn.row_factory = sqlite3.Row
        conn.executescript("""
            CREATE TABLE matches (match_id TEXT, match_name TEXT);
            CREATE TABLE odds_history (match_id TEXT);
            CREATE TABLE provider_results (provider TEXT, provider_match_id TEXT);
            CREATE TABLE validated_match_links (
                betclic_match_id TEXT, home_score INTEGER, away_score INTEGER,
                validation_status TEXT
            );
            CREATE TABLE prediction_history (
                match_id TEXT, generated_at_utc TEXT, kickoff_utc TEXT,
                prob_home REAL, prob_draw REAL, prob_away REAL, actual_outcome TEXT
            );
            INSERT INTO matches VALUES ('m1','private fixture'),('m2','private fixture 2');
            INSERT INTO odds_history VALUES ('m1'),('m1'),('m2');
            INSERT INTO provider_results VALUES ('p','r1'),('p','r1'),('q','r2');
            INSERT INTO validated_match_links VALUES ('m1',2,1,'CONFIRMED');
            INSERT INTO validated_match_links VALUES ('m2',1,1,'CONFIRMED');
            INSERT INTO prediction_history VALUES
              ('m1','2026-12-01T10:00:00Z','2026-12-01T12:00:00Z',0.5,0.3,0.2,'HOME'),
              ('m2','2026-12-01T13:00:00Z','2026-12-01T12:00:00Z',0.2,0.3,0.5,NULL),
              ('m1','2026-12-01T11:00:00Z','2026-12-01T12:00:00Z',0.5,0.3,0.2,'HOME');
        """)
        return conn

    def test_counts_unique_matches_separately_from_snapshots(self):
        conn = self.make_db()
        metrics = collect_metrics(conn)
        self.assertEqual(metrics["unique_betclic_matches"], 2)
        self.assertEqual(metrics["odds_rows"], 3)
        self.assertEqual(metrics["provider_result_rows"], 3)
        self.assertEqual(metrics["provider_result_fixtures"], 2)
        self.assertEqual(metrics["confirmed_result_matches"], 2)
        self.assertEqual(metrics["prediction_snapshots"], 3)
        self.assertEqual(metrics["unique_matches_with_prediction"], 2)
        self.assertEqual(metrics["unique_matches_with_valid_prematch_prediction"], 1)
        self.assertEqual(metrics["confirmed_matches_with_valid_prematch_prediction"], 1)
        self.assertEqual(metrics["evaluated_prediction_snapshots"], 2)
        conn.close()

    def test_conflicting_confirmed_scores_are_excluded(self):
        conn = self.make_db()
        conn.execute("INSERT INTO validated_match_links VALUES ('m1',0,4,'CONFIRMED')")
        self.assertEqual(collect_metrics(conn)["confirmed_result_matches"], 1)
        conn.close()

    def test_separates_past_unconfirmed_from_future_predicted_matches(self):
        conn = self.make_db()
        conn.executescript("""
            INSERT INTO prediction_history VALUES
              ('m3','2026-12-01T12:00:00Z','2026-12-01T14:00:00Z',0.4,0.3,0.3,NULL),
              ('m4','2026-12-01T12:00:00Z','2026-12-01T18:00:00Z',0.4,0.3,0.3,NULL),
              ('m5','2026-12-01T09:00:00Z','2026-12-01T11:00:00Z',0.4,0.3,0.3,NULL);
        """)
        metrics = collect_metrics(conn, as_of="2026-12-01T13:00:00Z")
        self.assertEqual(
            metrics["prematch_matches_kickoff_passed_without_confirmed_result"], 1
        )
        self.assertEqual(
            metrics["future_matches_with_valid_prematch_prediction"], 2
        )
        conn.close()

    def test_migrates_legacy_growth_snapshot_without_faking_new_deltas(self):
        conn = self.make_db()
        conn.execute("""
            CREATE TABLE history_growth_snapshots (
                workflow_run_id TEXT PRIMARY KEY,
                generated_at_utc TEXT NOT NULL,
                unique_betclic_matches INTEGER NOT NULL,
                matches_with_odds INTEGER NOT NULL,
                odds_rows INTEGER NOT NULL,
                provider_result_rows INTEGER NOT NULL,
                provider_result_fixtures INTEGER NOT NULL,
                confirmed_result_matches INTEGER NOT NULL,
                prediction_snapshots INTEGER NOT NULL,
                unique_matches_with_prediction INTEGER NOT NULL,
                unique_matches_with_valid_prematch_prediction INTEGER NOT NULL,
                confirmed_matches_with_prediction INTEGER NOT NULL,
                confirmed_matches_with_valid_prematch_prediction INTEGER NOT NULL,
                evaluated_prediction_snapshots INTEGER NOT NULL,
                unique_matches_with_evaluated_prediction INTEGER NOT NULL
            )
        """)
        conn.execute("""
            INSERT INTO history_growth_snapshots VALUES (
                'old-run','2026-12-04T09:00:00Z',2,2,3,3,2,2,3,2,1,2,1,2,1
            )
        """)
        metrics = collect_metrics(conn, as_of="2026-12-04T10:00:00Z")
        report = record_snapshot(conn, "new-run", "2026-12-04T10:00:00Z", metrics)
        self.assertIsNone(
            report["delta_since_previous_run"][
                "prematch_matches_kickoff_passed_without_confirmed_result"
            ]
        )
        self.assertIsNone(
            report["delta_since_previous_run"][
                "future_matches_with_valid_prematch_prediction"
            ]
        )
        columns = {row[1] for row in conn.execute(
            "PRAGMA table_info(history_growth_snapshots)"
        )}
        self.assertIn("future_matches_with_valid_prematch_prediction", columns)
        conn.close()

    def test_snapshot_delta_and_idempotent_run(self):
        conn = self.make_db()
        first = collect_metrics(conn)
        r1 = record_snapshot(conn, "run-1", "2026-12-04T10:00:00Z", first)
        self.assertIsNone(r1["delta_since_previous_run"]["odds_rows"])
        conn.execute("INSERT INTO odds_history VALUES ('m2')")
        second = collect_metrics(conn)
        r2 = record_snapshot(conn, "run-2", "2026-12-04T10:30:00Z", second)
        self.assertEqual(r2["delta_since_previous_run"]["odds_rows"], 1)
        record_snapshot(conn, "run-2", "2026-12-04T10:31:00Z", second)
        self.assertEqual(conn.execute("SELECT COUNT(*) FROM history_growth_snapshots").fetchone()[0], 2)
        conn.close()


if __name__ == "__main__":
    unittest.main()
