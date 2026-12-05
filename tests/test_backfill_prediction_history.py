import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from backfill_prediction_history import (
    admissible_row, audit_existing_database, audit_name_date_crosswalk,
    effective_generated_at, ensure_backfill_checkpoint, load_processed_artifact_ids,
    mark_artifact_processed, select_run_batch, load_scanned_run_ids,
    mark_run_scanned, MAX_RUNS_PER_EXECUTION, checkpoint_run_key,
    list_run_sources, PUBLIC_REPO, PRIVATE_REPO, MAIN_WORKFLOW, PILOT_WORKFLOW,
)


class BackfillBatchTests(unittest.TestCase):
    def test_default_batch_size_is_twelve_within_workflow_budget(self):
        self.assertEqual(MAX_RUNS_PER_EXECUTION, 12)

    def test_run_batch_is_bounded_and_preserves_newest_first_order(self):
        runs = [(f"run-{i}", f"2026-12-{i:02d}") for i in range(1, 9)]
        self.assertEqual(
            [run_id for run_id, _ in select_run_batch(runs, set(), limit=3)],
            ["run-1", "run-2", "run-3"],
        )
        self.assertEqual(
            [run_id for run_id, _ in select_run_batch(runs[3:], set(), limit=3)],
            ["run-4", "run-5", "run-6"],
        )

    def test_checkpoint_keys_preserve_public_history_and_namespace_private_runs(self):
        self.assertEqual(checkpoint_run_key(PUBLIC_REPO, "123"), "123")
        self.assertEqual(
            checkpoint_run_key(PRIVATE_REPO, "123"),
            f"{PRIVATE_REPO}::123",
        )

    def test_run_batch_handles_public_and_private_sources_without_collisions(self):
        runs = [
            (PUBLIC_REPO, "run-public", "2026-12-05T10:00:00Z"),
            (PRIVATE_REPO, "run-private-old", "2026-12-04T10:00:00Z"),
            (PRIVATE_REPO, "run-private-new", "2026-12-05T09:00:00Z"),
        ]
        seen = {checkpoint_run_key(PRIVATE_REPO, "run-private-old")}
        selected = select_run_batch(runs, seen, limit=5)
        self.assertEqual(
            [(repo, run_id) for repo, run_id, _ in selected],
            [(PUBLIC_REPO, "run-public"), (PRIVATE_REPO, "run-private-new")],
        )

    def test_run_sources_merge_main_and_pilot_workflows_from_both_repositories(self):
        def fake_list_runs(repo, workflow_path):
            values = {
                (PUBLIC_REPO, MAIN_WORKFLOW): [("public-main", "2026-12-05T08:00:00Z")],
                (PRIVATE_REPO, MAIN_WORKFLOW): [("private-main", "2026-12-05T09:00:00Z")],
                (PUBLIC_REPO, PILOT_WORKFLOW): [("public-pilot", "2026-12-05T07:00:00Z")],
                (PRIVATE_REPO, PILOT_WORKFLOW): [("private-pilot", "2026-12-05T06:00:00Z")],
            }
            return values[(repo, workflow_path)]
        with patch("backfill_prediction_history.list_runs", side_effect=fake_list_runs):
            sources = list_run_sources()
        self.assertEqual(
            [(source[0], source[1]) for source in sources],
            [
                (PRIVATE_REPO, "private-main"),
                (PUBLIC_REPO, "public-main"),
                (PUBLIC_REPO, "public-pilot"),
                (PRIVATE_REPO, "private-pilot"),
            ],
        )

    def test_run_batch_rejects_non_positive_limit(self):
        with self.assertRaises(ValueError):
            select_run_batch([("run-1", "2026-12-01")], set(), limit=0)


class BackfillValidationTests(unittest.TestCase):
    def row(self):
        return {
            "match_id": "m-1", "match_name": "Home - Away",
            "kickoff_utc": "2026-11-27T20:00:00Z",
            "prediction": "HOME", "prob_home": "0.55",
            "prob_draw": "0.25", "prob_away": "0.20",
            "model_status": "EXPERIMENTAL",
        }

    def test_accepts_valid_strictly_pre_match_snapshot(self):
        self.assertTrue(admissible_row(self.row(), "2026-11-27T18:00:00Z"))

    def test_exact_row_timestamp_recovers_prematch_forecast_even_if_artifact_uploaded_later(self):
        row = self.row()
        row["generated_at_utc"] = "2026-11-27T18:00:00Z"
        artifact_uploaded = "2026-11-28T08:00:00Z"
        self.assertEqual(effective_generated_at(row, artifact_uploaded),
                         "2026-11-27T18:00:00Z")
        self.assertTrue(admissible_row(
            row, effective_generated_at(row, artifact_uploaded)))

    def test_legacy_rows_still_use_conservative_artifact_timestamp(self):
        row = self.row()
        artifact_uploaded = "2026-11-28T08:00:00Z"
        self.assertEqual(effective_generated_at(row, artifact_uploaded),
                         artifact_uploaded)
        self.assertFalse(admissible_row(
            row, effective_generated_at(row, artifact_uploaded)))

    def test_rejects_snapshot_at_or_after_kickoff(self):
        self.assertFalse(admissible_row(self.row(), "2026-11-27T20:00:00Z"))
        self.assertFalse(admissible_row(self.row(), "2026-11-27T21:00:00Z"))

    def test_rejects_invalid_probabilities(self):
        row = self.row()
        row["prob_away"] = "0.80"
        self.assertFalse(admissible_row(row, "2026-11-27T18:00:00Z"))
        row["prob_away"] = "nan"
        self.assertFalse(admissible_row(row, "2026-11-27T18:00:00Z"))

    def test_rejects_missing_required_fields_and_invalid_outcome(self):
        row = self.row()
        row["match_id"] = ""
        self.assertFalse(admissible_row(row, "2026-11-27T18:00:00Z"))
        row = self.row()
        row["prediction"] = "NO_BET"
        self.assertFalse(admissible_row(row, "2026-11-27T18:00:00Z"))


class BackfillDatabaseAuditTests(unittest.TestCase):
    def test_audit_counts_unique_existing_new_and_confirmed_candidates_read_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "history.db"
            with sqlite3.connect(db_path) as conn:
                conn.execute("""
                    CREATE TABLE prediction_history (
                        workflow_run_id TEXT, match_id TEXT, actual_outcome TEXT
                    )
                """)
                conn.execute(
                    "INSERT INTO prediction_history VALUES ('run-1', 'm-1', 'HOME')"
                )
                conn.execute("""
                    CREATE TABLE validated_match_links (
                        betclic_match_id TEXT, home_score INTEGER, away_score INTEGER,
                        validation_status TEXT
                    )
                """)
                conn.execute(
                    "INSERT INTO validated_match_links VALUES ('m-2', 2, 1, 'CONFIRMED')"
                )
                conn.execute(
                    "INSERT INTO validated_match_links VALUES ('m-3', 1, 0, 'CONFIRMED')"
                )
                conn.execute(
                    "INSERT INTO validated_match_links VALUES ('m-3', 0, 1, 'CONFIRMED')"
                )

            candidates = {("run-1", "m-1"), ("run-2", "m-1"),
                          ("run-3", "m-2"), ("run-4", "m-3")}
            with patch("backfill_prediction_history.DB_PATH", db_path):
                audit = audit_existing_database(candidates)

            self.assertEqual(audit["unique_candidate_keys"], 4)
            self.assertEqual(audit["unique_candidate_match_ids"], 3)
            self.assertEqual(audit["already_in_database_keys"], 1)
            self.assertEqual(audit["new_candidate_keys"], 3)
            self.assertEqual(audit["candidate_matches_with_evaluated_prediction"], 1)
            self.assertEqual(audit["candidate_matches_with_unambiguous_confirmed_score"], 1)
            self.assertNotIn("candidate_ids_sample", audit)
            self.assertNotIn("m-1", audit["candidate_id_fingerprints_sample"])
            self.assertNotIn("m-2", audit["confirmed_betclic_id_fingerprints_sample"])

            with sqlite3.connect(db_path) as conn:
                self.assertEqual(
                    conn.execute("SELECT COUNT(*) FROM prediction_history").fetchone()[0],
                    1,
                )


class BackfillCheckpointTests(unittest.TestCase):
    def test_completed_runs_are_checkpointed_and_batch_advances(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "history.db"
            ensure_backfill_checkpoint(db_path)
            self.assertEqual(load_scanned_run_ids(db_path), set())
            mark_run_scanned("run-1", 2, db_path)
            mark_run_scanned("run-1", 2, db_path)
            self.assertEqual(load_scanned_run_ids(db_path), {"run-1"})
            runs = [(f"run-{i}", f"2026-12-{i:02d}") for i in range(1, 9)]
            selected = select_run_batch(runs, load_scanned_run_ids(db_path), limit=3)
            self.assertEqual([run_id for run_id, _ in selected],
                             ["run-2", "run-3", "run-4"])

    def test_completed_artifacts_are_checkpointed_and_not_reprocessed(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "history.db"
            ensure_backfill_checkpoint(db_path)
            self.assertEqual(load_processed_artifact_ids(db_path), set())
            mark_artifact_processed(
                "artifact-123", "run-456", "model-report",
                "2026-12-01T12:00:00Z", 14, 12, db_path,
            )
            self.assertEqual(load_processed_artifact_ids(db_path), {"artifact-123"})
            # Re-marking the same artifact is idempotent and preserves first record.
            mark_artifact_processed(
                "artifact-123", "run-456", "model-report",
                "2026-12-01T12:00:00Z", 99, 99, db_path,
            )
            with sqlite3.connect(db_path) as conn:
                row = conn.execute("""
                    SELECT eligible_rows, inserted_rows
                    FROM prediction_backfill_artifacts WHERE artifact_id='artifact-123'
                """).fetchone()
            self.assertEqual(row, (14, 12))


class HistoricalCrosswalkTests(unittest.TestCase):
    def test_crosswalk_is_read_only_strict_and_aggregate_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "history.db"
            with sqlite3.connect(db_path) as conn:
                conn.execute("CREATE TABLE matches (match_id TEXT, match_name TEXT, match_date TEXT, sport TEXT)")
                conn.executemany(
                    "INSERT INTO matches VALUES (?, ?, ?, ?)",
                    [
                        ("private-1", "Arsenal - Chelsea", "2026-11-27T20:00:00Z", "football"),
                        ("private-2", "Liverpool - Everton", "2026-11-27T20:00:00Z", "football"),
                        ("private-3", "Liverpool - Everton", "2026-11-27T20:00:00Z", "football"),
                        ("private-4", "Arsenal Women - Chelsea Women", "2026-11-27T20:00:00Z", "football"),
                    ],
                )
            fixtures = {
                "archive-a": {("Arsenal - Chelsea", "2026-11-27T20:00:00Z")},
                "archive-b": {("Liverpool - Everton", "2026-11-27T20:00:00Z")},
                "archive-c": {("Manchester - City", "2026-11-27T20:00:00Z")},
                "archive-d": {
                    ("Arsenal - Chelsea", "2026-11-27T20:00:00Z"),
                    ("Arsenal - Chelsea", "2026-11-27T21:00:00Z"),
                },
                "archive-e": {("Chelsea - Arsenal", "2026-11-27T20:00:00Z")},
                "archive-f": {("Arsenal - Chelsea", "2026-11-28T10:00:00Z")},
            }
            with patch("backfill_prediction_history.DB_PATH", db_path):
                audit = audit_name_date_crosswalk(fixtures)
            self.assertEqual(audit["fixtures_examined"], 6)
            self.assertEqual(audit["unique_crosswalk_candidates"], 1)
            self.assertEqual(audit["ambiguous_crosswalk_candidates"], 2)
            self.assertEqual(audit["no_crosswalk_candidate"], 3)
            self.assertEqual(audit["conflicting_archive_fixtures"], 1)
            self.assertEqual(audit["crosswalk_policy"], "READ_ONLY_AGGREGATE_ONLY_NO_LINKS")
            self.assertNotIn("private-1", str(audit))
            self.assertNotIn("Arsenal", str(audit))
            with sqlite3.connect(db_path) as conn:
                self.assertEqual(conn.execute("SELECT COUNT(*) FROM matches").fetchone()[0], 4)
                self.assertFalse(conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name='validated_match_links'"
                ).fetchone())


if __name__ == "__main__":
    unittest.main()
