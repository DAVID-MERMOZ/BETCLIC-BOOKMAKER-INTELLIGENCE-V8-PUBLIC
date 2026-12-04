import sqlite3
import tempfile
import unittest
from pathlib import Path

from backfill_feedback_metadata import (
    ensure_schema,
    mark_run_scanned,
    scanned_run_ids,
    unscanned_runs,
    select_run_batch,
)


class FeedbackMetadataRunCheckpointTests(unittest.TestCase):
    def test_existing_artifact_checkpoints_seed_scanned_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "history.db"
            with sqlite3.connect(db_path) as conn:
                conn.execute("""
                    CREATE TABLE prediction_feedback_metadata_artifacts (
                        artifact_id TEXT PRIMARY KEY,
                        run_id TEXT NOT NULL,
                        processed_at_utc TEXT NOT NULL,
                        updated_rows INTEGER NOT NULL DEFAULT 0
                    )
                """)
                conn.execute(
                    "INSERT INTO prediction_feedback_metadata_artifacts VALUES (?, ?, ?, ?)",
                    ("artifact-1", "run-123", "2026-12-03T12:00:00+00:00", 0),
                )
            ensure_schema(db_path)
            self.assertIn("run-123", scanned_run_ids(db_path))

    def test_unscanned_runs_excludes_only_completed_checkpoints(self):
        runs = [("run-1", "2026-12-03"), ("run-2", "2026-12-04")]
        self.assertEqual(
            unscanned_runs(runs, {"run-1"}),
            [("run-2", "2026-12-04")],
        )


    def test_run_batch_is_bounded_and_remaining_runs_stay_pending(self):
        runs = [(f"run-{i}", f"2026-12-{i:02d}") for i in range(1, 7)]
        first_batch = select_run_batch(runs, {"run-1"}, limit=2)
        self.assertEqual([row[0] for row in first_batch], ["run-2", "run-3"])
        seen_after_first = {"run-1", *(row[0] for row in first_batch)}
        second_batch = select_run_batch(runs, seen_after_first, limit=2)
        self.assertEqual([row[0] for row in second_batch], ["run-4", "run-5"])

    def test_run_batch_rejects_non_positive_limit(self):
        with self.assertRaises(ValueError):
            select_run_batch([("run-1", "2026-12-01")], set(), limit=0)

    def test_mark_run_scanned_is_durable_and_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "history.db"
            ensure_schema(db_path)
            mark_run_scanned("run-456", 2, db_path)
            mark_run_scanned("run-456", 2, db_path)
            self.assertEqual(scanned_run_ids(db_path), {"run-456"})
            with sqlite3.connect(db_path) as conn:
                count = conn.execute(
                    "SELECT COUNT(*) FROM prediction_feedback_metadata_scanned_runs"
                ).fetchone()[0]
            self.assertEqual(count, 1)


if __name__ == "__main__":
    unittest.main()
