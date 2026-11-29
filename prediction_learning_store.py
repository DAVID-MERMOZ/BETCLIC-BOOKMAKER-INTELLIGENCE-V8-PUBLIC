"""Persistent public archive for forecast outputs only.

This store deliberately never opens the private SQLite database and never copies
validated result links from it. Any legacy result labels or link rows previously
copied into this public archive are cleared before the next public snapshot.
"""
import csv
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

DB_PATH = Path("data/betclic_prediction_learning.db")
CSV_PATH = Path("reports/team_form_predictions.csv")


def ensure_schema(conn):
    conn.execute("""
        CREATE TABLE IF NOT EXISTS prediction_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            workflow_run_id TEXT NOT NULL,
            match_id TEXT NOT NULL,
            match_name TEXT NOT NULL,
            generated_at_utc TEXT NOT NULL,
            kickoff_utc TEXT NOT NULL,
            prediction TEXT NOT NULL,
            prob_home REAL NOT NULL,
            prob_draw REAL NOT NULL,
            prob_away REAL NOT NULL,
            model_status TEXT NOT NULL,
            actual_outcome TEXT,
            actual_home_score INTEGER,
            actual_away_score INTEGER,
            evaluated_at_utc TEXT,
            UNIQUE(workflow_run_id, match_id)
        )
    """)
    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_learning_match
        ON prediction_history(match_id, generated_at_utc)
    """)


def sanitize_public_archive(conn):
    """Remove result/link data that could have originated in the private DB."""
    conn.execute("DROP TABLE IF EXISTS validated_match_links")
    conn.execute("""
        UPDATE prediction_history
        SET actual_outcome=NULL,
            actual_home_score=NULL,
            actual_away_score=NULL,
            evaluated_at_utc=NULL
        WHERE actual_outcome IS NOT NULL
           OR actual_home_score IS NOT NULL
           OR actual_away_score IS NOT NULL
           OR evaluated_at_utc IS NOT NULL
    """)


def persist_and_evaluate(db_path=DB_PATH, csv_path=CSV_PATH, run_id=None,
                         generated_at=None):
    """Persist forecasts only; private result evaluation remains private."""
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    run_id = str(run_id or os.getenv("GITHUB_RUN_ID") or
                 "local-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S"))
    generated_at = generated_at or datetime.now(timezone.utc).isoformat()
    rows = []
    if Path(csv_path).is_file():
        with Path(csv_path).open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))

    with sqlite3.connect(db_path) as conn:
        ensure_schema(conn)
        sanitize_public_archive(conn)
        inserted = 0
        for row in rows:
            try:
                match_id = str(row["match_id"]).strip()
                kickoff = str(row["kickoff_utc"]).strip()
                name = str(row["match_name"]).strip()
                prediction = str(row["prediction"]).strip().upper()
                probs = [float(row[k]) for k in
                         ("prob_home", "prob_draw", "prob_away")]
                if (not match_id or not kickoff or not name
                    or prediction not in {"HOME", "DRAW", "AWAY"}
                    or any(p < 0 or p > 1 for p in probs)
                    or abs(sum(probs) - 1.0) > 0.001):
                    continue
            except (KeyError, TypeError, ValueError, OverflowError):
                continue
            cur = conn.execute("""
                INSERT OR IGNORE INTO prediction_history (
                    workflow_run_id, match_id, match_name, generated_at_utc,
                    kickoff_utc, prediction, prob_home, prob_draw, prob_away,
                    model_status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (run_id, match_id, name, generated_at, kickoff, prediction,
                  *probs, str(row.get("model_status", "UNKNOWN"))))
            inserted += cur.rowcount

        total, pending = conn.execute("""
            SELECT COUNT(*), SUM(actual_outcome IS NULL) FROM prediction_history
        """).fetchone()

    result = {"inserted": inserted, "evaluated": 0,
              "total_snapshots": total, "pending_snapshots": pending or 0,
              "database": str(db_path),
              "result_source": "PRIVATE_DB_NOT_READ"}
    print("ARCHIVE PUBLIC DES PREDICTIONS :", result, flush=True)
    return result


if __name__ == "__main__":
    persist_and_evaluate()
