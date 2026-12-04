import csv
import sqlite3
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from targeted_market_refresh import (
    _daily_model_probabilities, _daily_raw_model_probabilities, apply_refresh_to_daily_sample, build_targeted_refresh,
)


class TargetedMarketRefreshTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.db = root / "db.sqlite"
        self.changes = root / "changes.csv"
        self.predictions = root / "predictions.csv"
        self.daily_predictions = root / "todays_sample_predictions.csv"
        with sqlite3.connect(self.db) as conn:
            conn.executescript("""
                CREATE TABLE matches (
                    match_id TEXT, match_name TEXT, match_date TEXT,
                    sport TEXT, is_live INTEGER
                );
                CREATE TABLE odds_history (
                    match_id TEXT, market_name TEXT, selection_name TEXT,
                    odds REAL, suspended INTEGER, collected_at TEXT
                );
            """)
            conn.execute("INSERT INTO matches VALUES ('m1','Alpha - Beta','2026-11-24T18:00:00Z','football',0)")
            conn.executemany(
                "INSERT INTO odds_history VALUES (?,?,?,?,?,?)",
                [
                    ("m1", "Résultat du match (t. rég)", "Alpha", 2.0, 0, "2026-11-23T10:00:00+00:00"),
                    ("m1", "Résultat du match (t. rég)", "Nul", 3.0, 0, "2026-11-23T10:00:00+00:00"),
                    ("m1", "Résultat du match (t. rég)", "Beta", 4.0, 0, "2026-11-23T10:00:00+00:00"),
                ],
            )
        with self.changes.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["match_id", "market_name", "latest_snapshot_at"])
            writer.writeheader()
            writer.writerow({"match_id": "m1", "market_name": "Résultat du match (t. rég)", "latest_snapshot_at": "2026-11-23T10:00:00+00:00"})
        with self.predictions.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["match_id", "match_name", "model_status"])
            writer.writeheader()
            writer.writerow({"match_id": "m1", "match_name": "Alpha - Beta", "model_status": "EXPERIMENTAL_NOT_VALIDATED"})

    def _write_daily_sample(self, extra_rows=None):
        fields = [
            "match_id", "match_name", "kickoff_utc", "prediction_1x2",
            "prob_home", "prob_draw", "prob_away",
            "model_raw_prob_home", "model_raw_prob_draw", "model_raw_prob_away",
            "model_calibrated_prob_home", "model_calibrated_prob_draw", "model_calibrated_prob_away",
            "raw_model_market_gap_pp", "consensus_method", "consensus_market_gap_pp", "market_status",
            "market_snapshot_utc", "market_snapshot_age_minutes",
            "market_prob_home", "market_prob_draw", "market_prob_away",
            "max_abs_edge_pp", "comparison_status", "action_status",
            "history_quality", "model_status", "probability_integrity_status",
        ]
        row = {
            "match_id": "m1",
            "match_name": "Alpha - Beta",
            "kickoff_utc": "2026-11-24T18:00:00+00:00",
            "prediction_1x2": "HOME",
            "prob_home": "0.500000",
            "prob_draw": "0.300000",
            "prob_away": "0.200000",
            "model_raw_prob_home": "0.600000",
            "model_raw_prob_draw": "0.200000",
            "model_raw_prob_away": "0.200000",
            "model_calibrated_prob_home": "0.600000",
            "model_calibrated_prob_draw": "0.200000",
            "model_calibrated_prob_away": "0.200000",
            "raw_model_market_gap_pp": "",
            "consensus_method": "MODEL_ONLY_NO_FRESH_MARKET",
            "consensus_market_gap_pp": "",
            "market_status": "NO_COMPLETE_PREMATCH_1X2",
            "market_snapshot_utc": "",
            "market_snapshot_age_minutes": "",
            "market_prob_home": "",
            "market_prob_draw": "",
            "market_prob_away": "",
            "max_abs_edge_pp": "",
            "comparison_status": "NO_MARKET",
            "action_status": "NO_BET_MODEL_UNVALIDATED",
            "history_quality": "STANDARD_3_PLUS",
            "model_status": "EXPERIMENTAL_NOT_VALIDATED",
            "probability_integrity_status": "VALID_SIMPLEX",
        }
        rows = [row] + list(extra_rows or [])
        with self.daily_predictions.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    def _read_daily_sample(self):
        with self.daily_predictions.open(newline="", encoding="utf-8") as handle:
            return list(csv.DictReader(handle))

    def tearDown(self):
        self.tmp.cleanup()

    def test_daily_raw_probabilities_normalize_six_decimal_csv_rounding(self):
        row = {
            "model_raw_prob_home": "0.118608",
            "model_raw_prob_draw": "0.281615",
            "model_raw_prob_away": "0.599778",
        }
        probabilities = _daily_raw_model_probabilities(row)
        self.assertAlmostEqual(sum(probabilities.values()), 1.0, places=12)
        self.assertAlmostEqual(probabilities["HOME"], 0.118608 / 1.000001, places=12)

    def test_daily_raw_probabilities_reject_materially_invalid_vector(self):
        row = {
            "model_raw_prob_home": "0.20",
            "model_raw_prob_draw": "0.20",
            "model_raw_prob_away": "0.20",
        }
        with self.assertRaises(ValueError):
            _daily_raw_model_probabilities(row)

    def test_daily_model_probabilities_prefers_feedback_calibrated_vector(self):
        row = {
            "model_raw_prob_home": "0.60", "model_raw_prob_draw": "0.20", "model_raw_prob_away": "0.20",
            "model_calibrated_prob_home": "0.30", "model_calibrated_prob_draw": "0.30", "model_calibrated_prob_away": "0.40",
        }
        self.assertEqual(_daily_model_probabilities(row), {
            "HOME": 0.30, "DRAW": 0.30, "AWAY": 0.40,
        })

    def test_refreshes_only_market_probabilities_and_preserves_model_status(self):
        rows = build_targeted_refresh(
            self.db, self.changes, self.predictions,
            datetime(2026, 11, 23, 12, tzinfo=timezone.utc),
        )
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["targeted_refresh_status"], "MARKET_ONLY_UPDATED")
        self.assertEqual(row["model_probabilities_status"], "UNCHANGED_NOT_RECALCULATED")
        self.assertEqual(row["model_status"], "EXPERIMENTAL_NOT_VALIDATED")
        self.assertAlmostEqual(
            row["market_prob_home"] + row["market_prob_draw"] + row["market_prob_away"],
            1.0, places=5,
        )

    def test_marks_stale_snapshot_as_stale_instead_of_updated(self):
        rows = build_targeted_refresh(
            self.db, self.changes, self.predictions,
            datetime(2026, 11, 24, 12, tzinfo=timezone.utc),
        )
        row = rows[0]
        self.assertEqual(row["market_status"], "STALE_PREMATCH_1X2_SNAPSHOT")
        self.assertEqual(row["targeted_refresh_status"], "INCOMPLETE")
        self.assertEqual(row["market_snapshot_utc"], "2026-11-23T10:00:00+00:00")
        self.assertEqual(row["market_prob_home"], "")

    def test_marks_missing_complete_market_as_incomplete(self):
        with sqlite3.connect(self.db) as conn:
            conn.execute("DELETE FROM odds_history WHERE selection_name='Beta'")
        rows = build_targeted_refresh(
            self.db, self.changes, self.predictions,
            datetime(2026, 11, 23, 12, tzinfo=timezone.utc),
        )
        self.assertEqual(rows[0]["targeted_refresh_status"], "INCOMPLETE")


    def test_excludes_quotes_collected_after_kickoff(self):
        with sqlite3.connect(self.db) as conn:
            conn.execute("UPDATE odds_history SET collected_at='2026-11-24T18:01:00+00:00'")
        rows = build_targeted_refresh(
            self.db, self.changes, self.predictions,
            datetime(2026, 11, 24, 17, tzinfo=timezone.utc),
        )
        self.assertEqual(rows[0]["targeted_refresh_status"], "INCOMPLETE")

    def test_rejects_match_already_started(self):
        rows = build_targeted_refresh(
            self.db, self.changes, self.predictions,
            datetime(2026, 11, 24, 18, tzinfo=timezone.utc),
        )
        self.assertEqual(rows[0]["market_status"], "MATCH_NOT_ELIGIBLE_PREMATCH")
        self.assertEqual(rows[0]["targeted_refresh_status"], "INCOMPLETE")

    def test_rejects_live_match(self):
        with sqlite3.connect(self.db) as conn:
            conn.execute("UPDATE matches SET is_live=1 WHERE match_id='m1'")
        rows = build_targeted_refresh(
            self.db, self.changes, self.predictions,
            datetime(2026, 11, 23, 12, tzinfo=timezone.utc),
        )
        self.assertEqual(rows[0]["market_status"], "MATCH_NOT_ELIGIBLE_PREMATCH")


    def test_ignores_non_1x2_market_changes(self):
        with self.changes.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle, fieldnames=["match_id", "market_name", "latest_snapshot_at"]
            )
            writer.writeheader()
            writer.writerow({
                "match_id": "m1",
                "market_name": "Total buts plus de 2,5",
                "latest_snapshot_at": "2026-11-23T10:00:00+00:00",
            })
        rows = build_targeted_refresh(
            self.db, self.changes, self.predictions,
            datetime(2026, 11, 23, 12, tzinfo=timezone.utc),
        )
        self.assertEqual(rows, [])

    def test_missing_change_timestamp_does_not_reuse_an_older_snapshot(self):
        with self.changes.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle, fieldnames=["match_id", "market_name", "latest_snapshot_at"]
            )
            writer.writeheader()
            writer.writerow({
                "match_id": "m1",
                "market_name": "Résultat du match (t. rég)",
                "latest_snapshot_at": "",
            })
        rows = build_targeted_refresh(
            self.db, self.changes, self.predictions,
            datetime(2026, 11, 23, 12, tzinfo=timezone.utc),
        )
        self.assertEqual(rows[0]["market_status"], "NO_COMPLETE_1X2_SNAPSHOT")
        self.assertEqual(rows[0]["targeted_refresh_status"], "INCOMPLETE")

    def test_does_not_reuse_snapshot_older_than_detected_change(self):
        with self.changes.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["match_id", "market_name", "latest_snapshot_at"])
            writer.writeheader()
            writer.writerow({
                "match_id": "m1",
                "market_name": "Résultat du match (t. rég)",
                "latest_snapshot_at": "2026-11-23T11:30:00+00:00",
            })
        rows = build_targeted_refresh(
            self.db, self.changes, self.predictions,
            datetime(2026, 11, 23, 12, tzinfo=timezone.utc),
        )
        self.assertEqual(rows[0]["targeted_refresh_status"], "INCOMPLETE")
        self.assertEqual(rows[0]["market_status"], "NO_COMPLETE_1X2_SNAPSHOT")

    def test_fresh_refresh_updates_telegram_sample_but_preserves_raw_model_probabilities(self):
        self._write_daily_sample()
        db_before = self.db.read_bytes()
        refresh_rows = build_targeted_refresh(
            self.db, self.changes, self.predictions,
            datetime(2026, 11, 23, 11, tzinfo=timezone.utc),
        )
        summary = apply_refresh_to_daily_sample(refresh_rows, self.daily_predictions)
        row = self._read_daily_sample()[0]

        self.assertEqual(summary["updated"], 1)
        self.assertEqual(summary["invalidated"], 0)
        self.assertEqual(db_before, self.db.read_bytes())
        self.assertEqual(row["model_raw_prob_home"], "0.600000")
        self.assertEqual(row["model_raw_prob_draw"], "0.200000")
        self.assertEqual(row["model_raw_prob_away"], "0.200000")
        self.assertEqual(row["market_status"], "AVAILABLE")
        self.assertAlmostEqual(float(row["market_prob_home"]), 0.461538, places=5)
        self.assertAlmostEqual(float(row["prob_home"]), 0.482308, places=5)
        self.assertAlmostEqual(float(row["prob_draw"]), 0.291538, places=5)
        self.assertEqual(row["prediction_1x2"], "HOME")
        self.assertEqual(row["action_status"], "NO_BET_MODEL_UNVALIDATED")

    def test_missing_post_change_snapshot_invalidates_older_daily_market(self):
        self._write_daily_sample()
        with self.changes.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle, fieldnames=["match_id", "market_name", "latest_snapshot_at"]
            )
            writer.writeheader()
            writer.writerow({
                "match_id": "m1",
                "market_name": "Résultat du match (t. rég)",
                "latest_snapshot_at": "2026-11-23T11:30:00+00:00",
            })
        refresh_rows = build_targeted_refresh(
            self.db, self.changes, self.predictions,
            datetime(2026, 11, 23, 12, tzinfo=timezone.utc),
        )
        self.assertEqual(refresh_rows[0]["market_status"], "NO_COMPLETE_1X2_SNAPSHOT")
        summary = apply_refresh_to_daily_sample(refresh_rows, self.daily_predictions)
        row = self._read_daily_sample()[0]

        self.assertEqual(summary["invalidated"], 1)
        self.assertEqual(row["market_prob_home"], "")
        self.assertEqual(row["market_prob_draw"], "")
        self.assertEqual(row["market_prob_away"], "")
        self.assertEqual(row["consensus_method"], "MODEL_ONLY_NO_FRESH_MARKET")
        self.assertAlmostEqual(float(row["prob_home"]), 0.6, places=6)
        self.assertEqual(row["comparison_status"], "NO_MARKET")

    def test_stale_targeted_snapshot_clears_daily_market_probabilities(self):
        self._write_daily_sample()
        refresh_rows = build_targeted_refresh(
            self.db, self.changes, self.predictions,
            datetime(2026, 11, 24, 12, tzinfo=timezone.utc),
        )
        summary = apply_refresh_to_daily_sample(refresh_rows, self.daily_predictions)
        row = self._read_daily_sample()[0]

        self.assertEqual(summary["invalidated"], 1)
        self.assertEqual(row["market_status"], "STALE_PREMATCH_1X2_SNAPSHOT")
        self.assertEqual(row["market_prob_home"], "")
        self.assertAlmostEqual(float(row["market_snapshot_age_minutes"]), 1560.0)
        self.assertAlmostEqual(float(row["prob_home"]), 0.6, places=6)

    def test_started_or_live_targeted_match_is_removed_before_telegram(self):
        self._write_daily_sample()
        refresh_rows = build_targeted_refresh(
            self.db, self.changes, self.predictions,
            datetime(2026, 11, 24, 18, tzinfo=timezone.utc),
        )
        summary = apply_refresh_to_daily_sample(refresh_rows, self.daily_predictions)

        self.assertEqual(summary["removed_ineligible"], 1)
        self.assertEqual(self._read_daily_sample(), [])

if __name__ == "__main__":
    unittest.main()
