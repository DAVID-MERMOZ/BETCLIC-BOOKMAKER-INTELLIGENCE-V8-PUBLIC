"""Persistent private archive for immutable pre-match forecast snapshots.

Only prediction-time fields are copied from the generated CSV. Private result links
and final scores are never read or published here. Schema upgrades are additive.
"""
import csv
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

DB_PATH = Path("data/betclic_prediction_learning.db")
CSV_PATH = Path("reports/team_form_predictions.csv")

EXTRA_COLUMNS = {
    "competition_name": "TEXT",
    "model_raw_prob_home": "REAL",
    "model_raw_prob_draw": "REAL",
    "model_raw_prob_away": "REAL",
    "feedback_status": "TEXT",
    "market_divergence_status": "TEXT",
    "market_divergence_calibrator_created_at_utc": "TEXT",
    "market_divergence_history_n": "INTEGER",
    "feedback_history_n": "INTEGER",
    "form_matches_home": "INTEGER",
    "form_matches_away": "INTEGER",
    "history_quality": "TEXT",
    "market_status": "TEXT",
    "market_snapshot_utc": "TEXT",
    "market_prob_home": "REAL",
    "market_prob_draw": "REAL",
    "market_prob_away": "REAL",
    "edge_home_pp": "REAL",
    "edge_draw_pp": "REAL",
    "edge_away_pp": "REAL",
    "max_abs_edge_pp": "REAL",
    "comparison_status": "TEXT",
    "action_status": "TEXT",
    "goal_model_status": "TEXT",
    "lambda_home": "REAL",
    "lambda_away": "REAL",
    "goal_history_home_n": "INTEGER",
    "goal_history_away_n": "INTEGER",
    "over_1_5": "REAL",
    "under_1_5": "REAL",
    "over_2_5": "REAL",
    "under_2_5": "REAL",
    "over_3_5": "REAL",
    "under_3_5": "REAL",
    "btts_yes": "REAL",
    "btts_no": "REAL",
    "market_movement_status": "TEXT",
    "market_movement_pattern": "TEXT",
    "movement_cause_status": "TEXT",
    "movement_snapshots_n": "INTEGER",
    "movement_opening_at": "TEXT",
    "movement_latest_at": "TEXT",
    "movement_delta_home_pp": "REAL",
    "movement_delta_draw_pp": "REAL",
    "movement_delta_away_pp": "REAL",
    "web_research_status": "TEXT",
    "web_research_triggered_moves": "TEXT",
    "web_research_checked_at_utc": "TEXT",
    "web_research_findings_json": "TEXT",
}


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
    existing = {row[1] for row in conn.execute("PRAGMA table_info(prediction_history)")}
    for name, kind in EXTRA_COLUMNS.items():
        if name not in existing:
            conn.execute(f"ALTER TABLE prediction_history ADD COLUMN {name} {kind}")
    conn.execute("""
        CREATE UNIQUE INDEX IF NOT EXISTS uq_public_learning_run_match
        ON prediction_history(workflow_run_id, match_id)
    """)
    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_learning_match
        ON prediction_history(match_id, generated_at_utc)
    """)


def sanitize_forecast_archive(conn):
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


def _optional(value, kind):
    if value is None or value == "":
        return None
    try:
        return int(value) if kind == "INTEGER" else float(value) if kind == "REAL" else str(value)
    except (TypeError, ValueError, OverflowError):
        return None


def persist_and_evaluate(db_path=DB_PATH, csv_path=CSV_PATH, run_id=None,
                         generated_at=None):
    """Persist forecast-time data only; private result evaluation remains private."""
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
        sanitize_forecast_archive(conn)
        inserted = 0
        for row in rows:
            try:
                match_id = str(row["match_id"]).strip()
                kickoff = str(row["kickoff_utc"]).strip()
                name = str(row["match_name"]).strip()
                prediction = str(row["prediction"]).strip().upper()
                probs = [float(row[k]) for k in ("prob_home", "prob_draw", "prob_away")]
                if (not match_id or not kickoff or not name
                    or prediction not in {"HOME", "DRAW", "AWAY"}
                    or any(p < 0 or p > 1 for p in probs)
                    or abs(sum(probs) - 1.0) > 0.001):
                    continue
            except (KeyError, TypeError, ValueError, OverflowError):
                continue

            columns = [
                "workflow_run_id", "match_id", "match_name", "generated_at_utc",
                "kickoff_utc", "prediction", "prob_home", "prob_draw", "prob_away",
                "model_status",
            ] + list(EXTRA_COLUMNS)
            values = [
                run_id, match_id, name, (row.get("generated_at_utc") or generated_at), kickoff, prediction,
                *probs, str(row.get("model_status", "UNKNOWN")),
            ] + [_optional(row.get(name), kind) for name, kind in EXTRA_COLUMNS.items()]
            placeholders = ",".join("?" for _ in columns)
            cur = conn.execute(
                f"INSERT OR IGNORE INTO prediction_history ({','.join(columns)}) "
                f"VALUES ({placeholders})", values)
            inserted += cur.rowcount
            # Corriger uniquement l’horodatage d’origine si une archive antérieure
            # avait utilisé l’heure d’exécution du workflow à la place de celle du CSV.
            row_generated_at = row.get("generated_at_utc")
            if row_generated_at:
                conn.execute("""
                    UPDATE prediction_history
                    SET generated_at_utc=?
                    WHERE workflow_run_id=? AND match_id=?
                      AND generated_at_utc<>?
                """, (row_generated_at, run_id, match_id, row_generated_at))

        total, pending = conn.execute(
            "SELECT COUNT(*), SUM(actual_outcome IS NULL) FROM prediction_history"
        ).fetchone()

    result = {"inserted": inserted, "evaluated": 0,
              "total_snapshots": total, "pending_snapshots": pending or 0,
              "database": str(db_path),
              "result_source": "PRIVATE_DB_NOT_READ",
              "archived_prediction_fields": len(EXTRA_COLUMNS)}
    print("ARCHIVE PRIVEE DES PREDICTIONS :", result, flush=True)
    return result


if __name__ == "__main__":
    persist_and_evaluate()
