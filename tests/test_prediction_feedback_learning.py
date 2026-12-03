import csv
import sqlite3
import tempfile
import joblib
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from prediction_history import persist_predictions
from prediction_feedback_learning import (
    CLASSES, apply_calibrator, fit_feedback_calibrator,
    load_completed_forecasts, load_walk_forward_oof_forecasts, valid_probs, save_validated_calibrator,
    load_validated_calibrator,
)


def make_rows(n=120):
    start = datetime(2024, 1, 1, tzinfo=timezone.utc)
    rows = []
    outcomes = ["HOME"] * 3 + ["DRAW"] * 1 + ["AWAY"] * 1
    for i in range(n):
        rows.append({
            "match_id": str(i),
            "kickoff": start + timedelta(days=i),
            "generated": start + timedelta(days=i, hours=-2),
            "outcome": outcomes[i % len(outcomes)],
            "probs": [0.8, 0.1, 0.1],
        })
    return rows


class PredictionFeedbackLearningTests(unittest.TestCase):
    def test_merge_archived_and_oof_deduplicates_canonical_match_ids(self):
        import hashlib
        from prediction_feedback_learning import combine_archived_and_oof_forecasts

        start = datetime(2026, 1, 1, tzinfo=timezone.utc)
        archived = [{
            "match_id": "betclic-1", "kickoff": start,
            "outcome": "HOME", "probs": [.6, .2, .2],
        }]
        same_hash = hashlib.sha256(b"betclic-1").hexdigest()[:24]
        oof = [
            {"match_id": same_hash, "kickoff": start + timedelta(hours=1),
             "outcome": "HOME", "probs": [.55, .25, .20]},
            {"match_id": "other-hash", "kickoff": start + timedelta(days=1),
             "outcome": "AWAY", "probs": [.2, .3, .5]},
        ]
        combined, audit = combine_archived_and_oof_forecasts(archived, oof)
        self.assertEqual(len(combined), 2)
        self.assertEqual(audit["overlap_deduplicated_n"], 1)
        self.assertEqual(audit["combined_unique_n"], 2)
        self.assertEqual(combined[0]["match_id"], "betclic-1")

    def test_merge_excludes_same_id_when_kickoff_date_or_outcome_conflicts(self):
        import hashlib
        from prediction_feedback_learning import combine_archived_and_oof_forecasts

        start = datetime(2026, 1, 1, tzinfo=timezone.utc)
        archived = [{
            "match_id": "betclic-2", "kickoff": start,
            "outcome": "HOME", "probs": [.6, .2, .2],
        }]
        same_hash = hashlib.sha256(b"betclic-2").hexdigest()[:24]
        oof = [{
            "match_id": same_hash, "kickoff": start + timedelta(days=1),
            "outcome": "AWAY", "probs": [.2, .3, .5],
        }]
        combined, audit = combine_archived_and_oof_forecasts(archived, oof)
        self.assertEqual(combined, [])
        self.assertEqual(audit["conflicting_same_id_excluded_n"], 1)

    def test_walk_forward_oof_loader_validates_and_deduplicates_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "oof.csv"
            with path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=[
                    "match_key_hash", "kickoff_utc", "outcome", "prob_home",
                    "prob_draw", "prob_away", "base_train_n", "source",
                ])
                writer.writeheader()
                writer.writerow({
                    "match_key_hash": "hash-1", "kickoff_utc": "2026-01-01T20:00:00Z",
                    "outcome": "HOME", "prob_home": ".6", "prob_draw": ".2",
                    "prob_away": ".2", "base_train_n": "80",
                    "source": "TEAM_FORM_EXPANDING_WINDOW_OOF",
                })
                writer.writerow({
                    "match_key_hash": "hash-2", "kickoff_utc": "2026-01-02T20:00:00Z",
                    "outcome": "AWAY", "prob_home": ".2", "prob_draw": ".3",
                    "prob_away": ".5", "base_train_n": "79",
                    "source": "TEAM_FORM_EXPANDING_WINDOW_OOF",
                })
                writer.writerow({
                    "match_key_hash": "hash-3", "kickoff_utc": "2026-01-03T20:00:00Z",
                    "outcome": "DRAW", "prob_home": ".3", "prob_draw": ".4",
                    "prob_away": ".3", "base_train_n": "90",
                    "source": "OTHER_SOURCE",
                })
            rows = load_walk_forward_oof_forecasts(path)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["match_id"], "hash-1")
            self.assertEqual(rows[0]["probs"], [.6, .2, .2])

    def test_invalid_probability_map_rejected(self):
        self.assertIsNone(valid_probs({
            "prob_home": 0.7, "prob_draw": 0.2, "prob_away": 0.2
        }))
        self.assertIsNone(valid_probs({
            "prob_home": float("nan"), "prob_draw": 0.2, "prob_away": 0.8
        }))

    def test_small_history_keeps_original_probabilities(self):
        fitted = fit_feedback_calibrator(make_rows(30))
        self.assertIsNone(fitted["model"])
        self.assertEqual(fitted["status"]["status"],
                         "FEEDBACK_DISABLED_INSUFFICIENT_HISTORY")
        raw = [0.6, 0.25, 0.15]
        self.assertEqual(apply_calibrator(raw, fitted), raw)

    def test_disabled_calibrator_preserves_probability_mapping(self):
        raw = {"HOME": 0.5, "DRAW": 0.3, "AWAY": 0.2}
        fitted = fit_feedback_calibrator(make_rows(30))
        self.assertEqual(apply_calibrator(raw, fitted), raw)

    def test_chronological_split_moves_boundary_for_simultaneous_kickoff_groups(self):
        from prediction_feedback_learning import _chronological_split

        start = datetime(2024, 1, 1, tzinfo=timezone.utc)
        rows = make_rows(80)
        # 75 distinct kickoff groups; five extra rows are simultaneous early
        # fixtures. A naive 75/25 group split leaves only 19 holdout rows.
        kickoffs = [start + timedelta(days=i) for i in range(75)]
        expanded = []
        for i, kickoff in enumerate(kickoffs):
            matching = [row for row in rows if row["match_id"] == str(i)]
            for row in matching:
                item = dict(row)
                item["kickoff"] = kickoff
                expanded.append(item)
            if i < 5:
                duplicate = dict(matching[0])
                duplicate["match_id"] = f"simultaneous-{i}"
                duplicate["kickoff"] = kickoff
                expanded.append(duplicate)
        train, holdout = _chronological_split(expanded)
        self.assertGreaterEqual(len(train), 50)
        self.assertGreaterEqual(len(holdout), 20)
        self.assertLess(max(row["kickoff"] for row in train),
                        min(row["kickoff"] for row in holdout))

    def test_feedback_reuses_last_milestone_between_ten_match_audits(self):
        fitted = fit_feedback_calibrator(make_rows(85))
        self.assertEqual(fitted["status"]["history_n"], 85)
        self.assertEqual(fitted["status"]["audit_sample_n"], 80)
        self.assertEqual(fitted["status"]["audit_first_kickoff_utc"], "2024-01-06T00:00:00+00:00")
        self.assertEqual(fitted["status"]["next_audit_at"], 90)
        self.assertIsNotNone(fitted["model"])
        self.assertEqual(fitted["status"]["rolling_validation_status"], "PASSED_BOTH_METRICS")

    def test_feedback_advances_training_sample_on_ten_match_milestone(self):
        fitted = fit_feedback_calibrator(make_rows(90))
        self.assertEqual(fitted["status"]["history_n"], 90)
        self.assertEqual(fitted["status"]["audit_sample_n"], 90)
        self.assertEqual(fitted["status"]["next_audit_at"], 100)
        self.assertIsNotNone(fitted["model"])
        self.assertEqual(fitted["status"]["rolling_validation_status"], "PASSED_BOTH_METRICS")

    def test_active_calibrator_preserves_probability_mapping(self):
        raw = {"HOME": 0.8, "DRAW": 0.1, "AWAY": 0.1}
        fitted = fit_feedback_calibrator(make_rows())
        calibrated = apply_calibrator(raw, fitted)
        self.assertEqual(set(calibrated), set(CLASSES))
        self.assertAlmostEqual(sum(calibrated.values()), 1.0, places=9)

    def test_calibrator_activates_only_after_holdout_gain(self):
        fitted = fit_feedback_calibrator(make_rows())
        self.assertIsNotNone(fitted["model"])
        self.assertEqual(fitted["status"]["status"],
                         "FEEDBACK_ACTIVE_VALIDATED_ON_CHRONOLOGICAL_HOLDOUT")
        self.assertGreaterEqual(fitted["status"]["brier_gain"], 0.002)
        self.assertGreaterEqual(fitted["status"]["logloss_gain"], 0.005)
        self.assertEqual(fitted["status"]["rolling_validation_status"], "PASSED_BOTH_METRICS")
        self.assertGreaterEqual(fitted["status"]["rolling_brier_gain"], 0.002)
        self.assertGreaterEqual(fitted["status"]["rolling_logloss_gain"], 0.005)
        calibrated = apply_calibrator([0.8, 0.1, 0.1], fitted)
        self.assertAlmostEqual(sum(calibrated), 1.0, places=9)
        self.assertNotEqual(calibrated, [0.8, 0.1, 0.1])

    def test_validated_calibrator_is_saved_and_reloaded(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "artifacts" / "feedback.joblib"
            fitted = fit_feedback_calibrator(make_rows())
            self.assertTrue(save_validated_calibrator(fitted, path))
            loaded = load_validated_calibrator(path)
            self.assertIsNotNone(loaded)
            raw = {"HOME": 0.8, "DRAW": 0.1, "AWAY": 0.1}
            calibrated = apply_calibrator(raw, loaded)
            self.assertAlmostEqual(sum(calibrated.values()), 1.0, places=9)
            self.assertEqual(loaded["status"]["status"],
                             "FEEDBACK_ACTIVE_VALIDATED_ON_CHRONOLOGICAL_HOLDOUT")
            self.assertEqual(loaded["status"]["rolling_validation_status"],
                             "PASSED_BOTH_METRICS")

    def test_old_single_holdout_calibrator_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "old-feedback.joblib"
            fitted = fit_feedback_calibrator(make_rows())
            joblib.dump({
                "schema_version": 1,
                "classes": list(CLASSES),
                "status": {
                    "status": "FEEDBACK_ACTIVE_VALIDATED_ON_CHRONOLOGICAL_HOLDOUT"
                },
                "model": fitted["model"],
            }, path)
            self.assertIsNone(load_validated_calibrator(path))

    def test_disabled_or_invalid_calibrator_is_never_persisted_or_loaded(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "feedback.joblib"
            disabled = fit_feedback_calibrator(make_rows(30))
            self.assertFalse(save_validated_calibrator(disabled, path))
            self.assertIsNone(load_validated_calibrator(path))
            path.write_bytes(b"not a joblib model")
            self.assertIsNone(load_validated_calibrator(path))

    def test_loads_latest_unique_confirmed_forecast_read_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "history.db"
            with sqlite3.connect(path) as conn:
                conn.execute("""
                    CREATE TABLE prediction_history (
                        match_id TEXT, generated_at_utc TEXT, kickoff_utc TEXT,
                        prob_home REAL, prob_draw REAL, prob_away REAL,
                        model_raw_prob_home REAL, model_raw_prob_draw REAL,
                        model_raw_prob_away REAL,
                        actual_outcome TEXT, actual_home_score INTEGER,
                        actual_away_score INTEGER
                    )
                """)
                kickoff = "2025-01-01T20:00:00+00:00"
                conn.executemany("""
                    INSERT INTO prediction_history VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, [
                    ("m1", "2025-01-01T17:00:00+00:00", kickoff,
                     .5, .3, .2, .45, .35, .20, "HOME", 2, 1),
                    ("m1", "2025-01-01T18:00:00+00:00", kickoff,
                     .6, .25, .15, .70, .20, .10, "HOME", 2, 1),
                    # Post-kickoff snapshot must not be used.
                    ("m1", "2025-01-01T21:00:00+00:00", kickoff,
                     .1, .2, .7, .10, .20, .70, "HOME", 2, 1),
                    # Conflicting score/result for another match excluded.
                    ("m2", "2025-01-01T17:00:00+00:00", kickoff,
                     .5, .3, .2, .50, .30, .20, "HOME", 1, 0),
                    ("m2", "2025-01-01T18:00:00+00:00", kickoff,
                     .5, .3, .2, .50, .30, .20, "AWAY", 0, 1),
                ])
            rows = load_completed_forecasts(path)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["match_id"], "m1")
            self.assertEqual(rows[0]["probs"], [.70, .20, .10])
            with sqlite3.connect(path) as conn:
                self.assertEqual(conn.execute(
                    "SELECT COUNT(*) FROM prediction_history").fetchone()[0], 5)


    def test_raw_timing_audit_reports_pending_prematch_coverage_separately(self):
        from prediction_feedback_learning import audit_raw_probability_timing

        rows = [
            {"match_id": "m1", "generated_at_utc": "2026-12-01T17:00:00Z",
             "kickoff_utc": "2026-12-01T20:00:00Z"},
            {"match_id": "m1", "generated_at_utc": "2026-12-01T18:00:00Z",
             "kickoff_utc": "2026-12-01T20:00:00Z"},
            {"match_id": "m2", "generated_at_utc": "2026-12-01T21:00:00Z",
             "kickoff_utc": "2026-12-01T20:00:00Z"},
            {"match_id": "m3", "generated_at_utc": "not-a-date",
             "kickoff_utc": "2026-12-01T20:00:00Z"},
        ]
        audit = audit_raw_probability_timing(rows)
        self.assertEqual(audit, {
            "pre_kickoff_snapshots": 2,
            "pre_kickoff_unique_matches": 1,
            "post_kickoff_snapshots": 1,
            "invalid_timestamp_snapshots": 1,
        })

    def test_legacy_confirmed_rows_require_explicit_unadjusted_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "legacy.db"
            with sqlite3.connect(path) as conn:
                conn.execute("""
                    CREATE TABLE prediction_history (
                        match_id TEXT, generated_at_utc TEXT, kickoff_utc TEXT,
                        prob_home REAL, prob_draw REAL, prob_away REAL,
                        model_status TEXT, feedback_status TEXT,
                        feedback_calibrator_created_at_utc TEXT,
                        actual_outcome TEXT, actual_home_score INTEGER,
                        actual_away_score INTEGER
                    )
                """)
                conn.execute("""
                    INSERT INTO prediction_history VALUES (
                        'legacy-1', '2025-01-01T17:00:00+00:00',
                        '2025-01-01T20:00:00+00:00', .55, .25, .20,
                        'EXPERIMENTAL_NOT_VALIDATED',
                        'FEEDBACK_DISABLED_INSUFFICIENT_HISTORY', '',
                        'HOME', 2, 0
                    )
                """)
            rows = load_completed_forecasts(path)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["probs"], [.55, .25, .20])

    def test_legacy_rows_with_active_calibrator_are_excluded(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "legacy-active.db"
            with sqlite3.connect(path) as conn:
                conn.execute("""
                    CREATE TABLE prediction_history (
                        match_id TEXT, generated_at_utc TEXT, kickoff_utc TEXT,
                        prob_home REAL, prob_draw REAL, prob_away REAL,
                        model_status TEXT, feedback_status TEXT,
                        feedback_calibrator_created_at_utc TEXT,
                        actual_outcome TEXT, actual_home_score INTEGER,
                        actual_away_score INTEGER
                    )
                """)
                conn.execute("""
                    INSERT INTO prediction_history VALUES (
                        'legacy-active', '2025-01-01T17:00:00+00:00',
                        '2025-01-01T20:00:00+00:00', .55, .25, .20,
                        'EXPERIMENTAL_NOT_VALIDATED',
                        'FEEDBACK_ACTIVE_VALIDATED_ON_CHRONOLOGICAL_HOLDOUT',
                        '2025-01-01T16:00:00+00:00', 'HOME', 2, 0
                    )
                """)
            self.assertEqual(load_completed_forecasts(path), [])

    def test_archived_forecast_becomes_feedback_eligible_after_confirmed_result(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_path = root / "history.db"
            csv_path = root / "predictions.csv"
            with sqlite3.connect(db_path) as conn:
                conn.execute("""
                    CREATE TABLE validated_match_links (
                        betclic_match_id TEXT, home_score INTEGER,
                        away_score INTEGER, validation_status TEXT
                    )
                """)
            fields = [
                "match_id", "match_name", "kickoff_utc", "prediction",
                "prob_home", "prob_draw", "prob_away", "model_raw_prob_home",
                "model_raw_prob_draw", "model_raw_prob_away", "model_status",
            ]
            with csv_path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerow({
                    "match_id": "betclic-42", "match_name": "Alpha - Beta",
                    "kickoff_utc": "2026-11-27T18:00:00+00:00",
                    "prediction": "HOME", "prob_home": "0.55",
                    "prob_draw": "0.25", "prob_away": "0.20",
                    "model_raw_prob_home": "0.70", "model_raw_prob_draw": "0.20",
                    "model_raw_prob_away": "0.10",
                    "model_status": "EXPERIMENTAL_NOT_VALIDATED",
                })

            first = persist_predictions(
                db_path, csv_path, "run-before-kickoff",
                "2026-11-27T16:00:00+00:00",
            )
            self.assertEqual(first["inserted"], 1)
            self.assertEqual(load_completed_forecasts(db_path), [])

            # A confirmed Betclic-ID link arrives after the match has finished.
            with sqlite3.connect(db_path) as conn:
                conn.execute("""
                    INSERT INTO validated_match_links
                    VALUES ('betclic-42', 2, 1, 'CONFIRMED')
                """)

            second = persist_predictions(
                db_path, csv_path, "run-after-kickoff",
                "2026-11-27T19:00:00+00:00",
            )
            self.assertEqual(second["inserted"], 1)
            self.assertEqual(second["evaluated"], 1)

            # The post-kickoff snapshot must remain unevaluated.
            with sqlite3.connect(db_path) as conn:
                snapshots = conn.execute("""
                    SELECT generated_at_utc, actual_outcome
                    FROM prediction_history
                    ORDER BY generated_at_utc
                """).fetchall()
            self.assertEqual(snapshots, [
                ("2026-11-27T16:00:00+00:00", "HOME"),
                ("2026-11-27T19:00:00+00:00", None),
            ])

            eligible = load_completed_forecasts(db_path)
            self.assertEqual(len(eligible), 1)
            self.assertEqual(eligible[0]["match_id"], "betclic-42")
            self.assertEqual(eligible[0]["outcome"], "HOME")
            self.assertEqual(eligible[0]["probs"], [0.70, 0.20, 0.10])

if __name__ == "__main__":
    unittest.main()
