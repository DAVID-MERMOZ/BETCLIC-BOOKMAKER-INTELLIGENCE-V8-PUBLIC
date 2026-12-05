import csv
import sqlite3
import tempfile
import unittest
from pathlib import Path

from prediction_learning_store import persist_and_evaluate


class PrivateForecastArchiveTests(unittest.TestCase):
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
                "match_id", "match_name", "generated_at_utc", "kickoff_utc", "prediction",
                "prob_home", "prob_draw", "prob_away",
                "model_raw_prob_home", "model_raw_prob_draw", "model_raw_prob_away",
                "model_status"])
            writer.writeheader()
            writer.writerow({
                "match_id": "fresh-1", "match_name": "Alpha - Beta",
                "generated_at_utc": "2026-11-30T17:00:00+00:00",
                "kickoff_utc": "2026-11-30T18:00:00+00:00",
                "prediction": "HOME", "prob_home": ".55",
                "prob_draw": ".25", "prob_away": ".20",
                "model_raw_prob_home": ".52", "model_raw_prob_draw": ".28",
                "model_raw_prob_away": ".20",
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
                SELECT actual_outcome, actual_home_score, actual_away_score, generated_at_utc
                FROM prediction_history
            """).fetchone()
            tables = {r[0] for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'")}
        self.assertEqual(row, (None, None, None, "2026-11-30T17:00:00+00:00"))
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


    def test_archives_market_and_goal_probabilities_without_result_labels(self):
        with self.csv.open("w", newline="", encoding="utf-8") as f:
            fields = [
                "match_id", "match_name", "kickoff_utc", "prediction",
                "prob_home", "prob_draw", "prob_away",
                "model_raw_prob_home", "model_raw_prob_draw", "model_raw_prob_away",
                "model_status",
                "competition_name", "market_status", "market_snapshot_utc",
                "market_prob_home", "market_prob_draw", "market_prob_away",
                "history_quality", "form_matches_home", "form_matches_away",
                "over_2_5", "btts_yes", "market_movement_status",
                "movement_snapshots_n", "action_status", "web_research_status",
                "web_research_triggered_moves", "web_research_checked_at_utc",
                "web_research_findings_json"
            ]
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerow({
                "match_id": "market-1", "match_name": "Gamma - Delta",
                "kickoff_utc": "2026-12-02T18:00:00+00:00",
                "prediction": "DRAW", "prob_home": ".30",
                "prob_draw": ".40", "prob_away": ".30",
                "model_raw_prob_home": ".28", "model_raw_prob_draw": ".42",
                "model_raw_prob_away": ".30",
                "model_status": "EXPERIMENTAL_NOT_VALIDATED",
                "competition_name": "Test League", "market_status": "AVAILABLE",
                "market_snapshot_utc": "2026-12-01T05:55:00+00:00",
                "market_prob_home": ".35", "market_prob_draw": ".32",
                "market_prob_away": ".33", "history_quality": "STANDARD_3_PLUS",
                "form_matches_home": "5", "form_matches_away": "4",
                "over_2_5": ".61", "btts_yes": ".58",
                "market_movement_status": "MOVEMENT_MEASURED",
                "movement_snapshots_n": "8", "action_status": "NO_BET_MODEL_UNVALIDATED",
                "web_research_status": "COMPLETED",
                "web_research_triggered_moves": "HOME_PRICE_DRIFT",
                "web_research_checked_at_utc": "2026-12-01T05:59:00+00:00",
                "web_research_findings_json": '[{"title":"Team news","source_name":"Official club"}]'
            })
        result = persist_and_evaluate(
            self.db, self.csv, "run-market", "2026-12-01T06:00:00+00:00")
        self.assertEqual(result["inserted"], 1)
        with sqlite3.connect(self.db) as conn:
            row = conn.execute("""
                SELECT market_status, market_prob_home, market_prob_draw,
                       market_prob_away, model_raw_prob_home, model_raw_prob_draw,
                       model_raw_prob_away, history_quality, form_matches_home,
                       over_2_5, btts_yes, market_movement_status,
                       movement_snapshots_n, action_status, web_research_status,
                       web_research_triggered_moves, web_research_checked_at_utc,
                       web_research_findings_json, actual_outcome
                FROM prediction_history WHERE match_id='market-1'
            """).fetchone()
        self.assertEqual(row[:1], ("AVAILABLE",))
        self.assertAlmostEqual(row[1], .35)
        self.assertAlmostEqual(row[2], .32)
        self.assertAlmostEqual(row[3], .33)
        self.assertAlmostEqual(row[4], .28)
        self.assertAlmostEqual(row[5], .42)
        self.assertAlmostEqual(row[6], .30)
        self.assertEqual(row[7], "STANDARD_3_PLUS")
        self.assertEqual(row[8], 5)
        self.assertAlmostEqual(row[9], .61)
        self.assertAlmostEqual(row[10], .58)
        self.assertEqual(row[11], "MOVEMENT_MEASURED")
        self.assertEqual(row[12], 8)
        self.assertEqual(row[13], "NO_BET_MODEL_UNVALIDATED")
        self.assertEqual(row[14], "COMPLETED")
        self.assertEqual(row[15], "HOME_PRICE_DRIFT")
        self.assertEqual(row[16], "2026-12-01T05:59:00+00:00")
        self.assertIn("Official club", row[17])
        self.assertIsNone(row[18])


if __name__ == "__main__":
    unittest.main()
