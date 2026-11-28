"""Fresh, durable store for forecasts produced from now on.

This database intentionally starts empty. It never imports legacy prediction
snapshots. Confirmed scores are copied by exact match ID from the canonical
private database; conflicting or unconfirmed scores remain pending.
"""
import csv
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

DB_PATH = Path("data/betclic_prediction_learning.db")
CSV_PATH = Path("reports/team_form_predictions.csv")
SOURCE_DB_PATH = Path("data/betclic_history.db")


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
    conn.execute("""
        CREATE TABLE IF NOT EXISTS validated_match_links (
            betclic_match_id TEXT NOT NULL,
            home_score INTEGER NOT NULL,
            away_score INTEGER NOT NULL,
            validation_status TEXT NOT NULL,
            PRIMARY KEY (betclic_match_id, home_score, away_score)
        )
    """)


def _confirmed_results(source_db):
    path = Path(source_db)
    if not path.is_file():
        return []
    uri = f"file:{path.resolve().as_posix()}?mode=ro"
    with sqlite3.connect(uri, uri=True) as src:
        tables = {r[0] for r in src.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")}
        if "validated_match_links" not in tables:
            return []
        return src.execute("""
            SELECT betclic_match_id, home_score, away_score, validation_status
            FROM validated_match_links
            WHERE validation_status='CONFIRMED'
              AND home_score IS NOT NULL AND away_score IS NOT NULL
        """).fetchall()


def persist_and_evaluate(db_path=DB_PATH, csv_path=CSV_PATH,
                         source_db=SOURCE_DB_PATH, run_id=None,
                         generated_at=None):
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

        results = _confirmed_results(source_db)
        conn.executemany("""
            INSERT OR IGNORE INTO validated_match_links
            VALUES (?, ?, ?, ?)
        """, results)
        evaluated = 0
        for match_id, home, away, variants in conn.execute("""
            SELECT betclic_match_id, MIN(home_score), MIN(away_score),
                   COUNT(DISTINCT CAST(home_score AS TEXT) || ':' ||
                                      CAST(away_score AS TEXT))
            FROM validated_match_links
            WHERE validation_status='CONFIRMED'
            GROUP BY betclic_match_id
        """).fetchall():
            if variants != 1:
                continue
            outcome = "HOME" if home > away else "AWAY" if home < away else "DRAW"
            cur = conn.execute("""
                UPDATE prediction_history
                SET actual_outcome=?, actual_home_score=?, actual_away_score=?,
                    evaluated_at_utc=?
                WHERE match_id=? AND actual_outcome IS NULL
                  AND generated_at_utc < kickoff_utc
            """, (outcome, home, away, datetime.now(timezone.utc).isoformat(),
                  str(match_id)))
            evaluated += cur.rowcount
        total, pending = conn.execute("""
            SELECT COUNT(*), SUM(actual_outcome IS NULL) FROM prediction_history
        """).fetchone()
    result = {"inserted": inserted, "evaluated": evaluated,
              "total_snapshots": total, "pending_snapshots": pending or 0,
              "database": str(db_path)}
    print("NOUVELLE BASE APPRENTISSAGE :", result, flush=True)
    return result


if __name__ == "__main__":
    persist_and_evaluate()
