"""Recover archived calibration provenance into the private prediction ledger.

Only additive metadata updates are made. Forecast probabilities, scores, and
match links are never changed. A legacy probability is eligible for feedback
only when its archived artifact proves calibration was disabled (or predates
the feedback field entirely).
"""
import csv
import os
import sqlite3
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from prediction_history import ensure_schema as ensure_prediction_history_schema
from backfill_prediction_history import (
    DB_PATH, PUBLIC_REPO, admissible_row, artifact_names, effective_generated_at,
    list_runs,
)

MAX_RUNS_PER_EXECUTION = 6
ARTIFACT_DOWNLOAD_TIMEOUT_SECONDS = 90


def ensure_schema(db_path=DB_PATH):
    with sqlite3.connect(db_path) as conn:
        ensure_prediction_history_schema(conn)
        cols = {r[1] for r in conn.execute("PRAGMA table_info(prediction_history)")}
        if "feedback_status" not in cols:
            conn.execute("ALTER TABLE prediction_history ADD COLUMN feedback_status TEXT")
        if "feedback_calibrator_created_at_utc" not in cols:
            conn.execute("ALTER TABLE prediction_history ADD COLUMN feedback_calibrator_created_at_utc TEXT")
        conn.execute("""
            CREATE TABLE IF NOT EXISTS prediction_feedback_metadata_artifacts (
                artifact_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                processed_at_utc TEXT NOT NULL,
                updated_rows INTEGER NOT NULL DEFAULT 0
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS prediction_feedback_metadata_scanned_runs (
                run_id TEXT PRIMARY KEY,
                scanned_at_utc TEXT NOT NULL,
                relevant_artifact_count INTEGER NOT NULL DEFAULT 0
            )
        """)
        # Migration: artifacts already checkpointed prove their parent runs
        # were fully scanned in earlier versions of this script.
        conn.execute("""
            INSERT OR IGNORE INTO prediction_feedback_metadata_scanned_runs
                (run_id, scanned_at_utc, relevant_artifact_count)
            SELECT run_id, MAX(processed_at_utc), COUNT(*)
            FROM prediction_feedback_metadata_artifacts
            GROUP BY run_id
        """)
        conn.commit()


def processed_ids(db_path=DB_PATH):
    with sqlite3.connect(db_path) as conn:
        return {str(r[0]) for r in conn.execute(
            "SELECT artifact_id FROM prediction_feedback_metadata_artifacts"
        )}


def scanned_run_ids(db_path=DB_PATH):
    with sqlite3.connect(db_path) as conn:
        return {str(r[0]) for r in conn.execute(
            "SELECT run_id FROM prediction_feedback_metadata_scanned_runs"
        )}


def mark_run_scanned(run_id, relevant_artifact_count, db_path=DB_PATH):
    with sqlite3.connect(db_path) as conn:
        conn.execute("""
            INSERT OR REPLACE INTO prediction_feedback_metadata_scanned_runs
                (run_id, scanned_at_utc, relevant_artifact_count)
            VALUES (?, ?, ?)
        """, (
            str(run_id), datetime.now(timezone.utc).isoformat(),
            int(relevant_artifact_count),
        ))
        conn.commit()


def unscanned_runs(runs, seen_run_ids):
    """Avoid re-listing immutable artifacts for runs already fully scanned."""
    seen = {str(value) for value in seen_run_ids}
    return [(run_id, created_at) for run_id, created_at in runs
            if str(run_id) not in seen]


def select_run_batch(runs, seen_run_ids, limit=MAX_RUNS_PER_EXECUTION):
    """Process a bounded batch; remaining runs stay eligible for the next run."""
    if limit < 1:
        raise ValueError("limit must be positive")
    return unscanned_runs(runs, seen_run_ids)[:limit]


def process_artifact(run_id, artifact_id, artifact_name, artifact_created_at, root, db_path=DB_PATH):
    target = root / f"meta-{run_id}-{artifact_id}"
    target.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.setdefault("GH_TOKEN", env.get("PRIVATE_REPO_TOKEN", ""))
    subprocess.run(
        ["gh", "run", "download", str(run_id), "--repo", PUBLIC_REPO,
         "--name", artifact_name, "--dir", str(target)],
        check=True, text=True, capture_output=True, env=env,
        timeout=ARTIFACT_DOWNLOAD_TIMEOUT_SECONDS,
    )
    updated = 0
    csv_files = list(target.rglob("team_form_predictions.csv"))
    with sqlite3.connect(db_path) as conn:
        for path in csv_files:
            with path.open(newline="", encoding="utf-8-sig") as stream:
                reader = csv.DictReader(stream)
                fields = set(reader.fieldnames or [])
                has_feedback_field = "feedback_status" in fields
                has_created_field = "feedback_calibrator_created_at_utc" in fields
                for row in reader:
                    generated = effective_generated_at(row, artifact_created_at)
                    if not admissible_row(row, generated):
                        continue
                    if not row.get("match_id"):
                        continue
                    if not has_feedback_field:
                        status = "LEGACY_NO_FEEDBACK_FIELD"
                    else:
                        status = (row.get("feedback_status") or "").strip() or "UNKNOWN_FEEDBACK_STATUS"
                    created = (row.get("feedback_calibrator_created_at_utc") or "").strip() if has_created_field else ""
                    cur = conn.execute("""
                        UPDATE prediction_history
                        SET feedback_status=?, feedback_calibrator_created_at_utc=?
                        WHERE workflow_run_id=? AND match_id=?
                          AND feedback_status IS NULL
                    """, (status, created or None, str(run_id), str(row["match_id"])))
                    updated += cur.rowcount
        conn.execute("""
            INSERT OR IGNORE INTO prediction_feedback_metadata_artifacts
            (artifact_id, run_id, processed_at_utc, updated_rows)
            VALUES (?, ?, ?, ?)
        """, (str(artifact_id), str(run_id), datetime.now(timezone.utc).isoformat(), updated))
        conn.commit()
    return updated


def main():
    ensure_schema()
    seen = processed_ids()
    seen_runs = scanned_run_ids()
    scanned = artifacts = updated = skipped = run_errors = 0
    runs_skipped = len(seen_runs)
    with tempfile.TemporaryDirectory(prefix="betclic-feedback-metadata-") as tmp:
        root = Path(tmp)
        try:
            all_runs = list_runs()
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            print("FEEDBACK_METADATA_RUN_LIST_ERROR", {
                "returncode": getattr(exc, "returncode", None),
                "timed_out": isinstance(exc, subprocess.TimeoutExpired),
            }, flush=True)
            return
        pending_runs = unscanned_runs(all_runs, seen_runs)
        selected_runs = select_run_batch(all_runs, seen_runs)
        print("FEEDBACK_METADATA_BATCH", {
            "pending_runs": len(pending_runs),
            "selected_runs": len(selected_runs),
            "max_runs_per_execution": MAX_RUNS_PER_EXECUTION,
        }, flush=True)
        for run_id, _ in selected_runs:
            scanned += 1
            try:
                candidates = [
                    item for item in artifact_names(run_id)
                    if item[1].startswith("betclic-model-and-reports-")
                ]
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
                run_errors += 1
                print("FEEDBACK_METADATA_RUN_SCAN_ERROR", {
                    "run_id": str(run_id),
                    "returncode": getattr(exc, "returncode", None),
                    "timed_out": isinstance(exc, subprocess.TimeoutExpired),
                }, flush=True)
                continue

            run_ok = True
            for artifact_id, name, created_at in candidates:
                if artifact_id in seen:
                    skipped += 1
                    continue
                try:
                    count = process_artifact(run_id, artifact_id, name, created_at, root)
                except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
                    run_ok = False
                    run_errors += 1
                    print("FEEDBACK_METADATA_ARTIFACT_ERROR", {
                        "run_id": str(run_id), "artifact_id": str(artifact_id),
                        "returncode": getattr(exc, "returncode", None),
                        "timed_out": isinstance(exc, subprocess.TimeoutExpired),
                    }, flush=True)
                    continue
                artifacts += 1
                updated += count
                seen.add(artifact_id)

            # Only checkpoint a run after every relevant artifact was processed
            # or was already checkpointed. Failed downloads remain retryable.
            if run_ok:
                mark_run_scanned(run_id, len(candidates))
                seen_runs.add(str(run_id))
    with sqlite3.connect(DB_PATH) as conn:
        total = conn.execute("SELECT COUNT(*) FROM prediction_history").fetchone()[0]
        rows = conn.execute("""
            SELECT feedback_status, COUNT(*)
            FROM prediction_history
            GROUP BY feedback_status
        """).fetchall()
        integrity = conn.execute("PRAGMA quick_check").fetchone()[0]
    print("FEEDBACK_METADATA_BACKFILL", {
        "successful_runs_scanned": scanned, "runs_skipped_checkpoint": runs_skipped,
        "runs_checkpointed_total": len(seen_runs), "run_scan_errors": run_errors,
        "artifacts_processed": artifacts,
        "artifacts_skipped_checkpoint": skipped, "rows_updated": updated,
        "prediction_snapshots": total, "status_counts": dict(rows),
        "sqlite_integrity": integrity,
        "write_scope": "METADATA_ONLY_NO_PROBABILITY_SCORE_OR_LINK_CHANGES",
    }, flush=True)
    if integrity != "ok":
        raise RuntimeError("SQLite quick_check failed after metadata-only update")


if __name__ == "__main__":
    main()
