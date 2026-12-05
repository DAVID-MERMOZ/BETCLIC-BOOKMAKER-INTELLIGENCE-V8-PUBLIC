"""Bounded, non-destructive backfill of missing Betclic competition metadata.

Only fills matches.competition_name when it is NULL/blank. Raw match IDs and
names stay in the private SQLite database; console/report output is aggregate.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import os
import sqlite3
import threading
from pathlib import Path

DB_PATH = Path("data/betclic_history.db")
REPORT_PATH = Path("reports/competition_metadata_backfill.json")
DEFAULT_LIMIT = 80
MAX_WORKERS = 3
MAX_ATTEMPTS = 3
_thread_local = threading.local()


def _get(value, key):
    if isinstance(value, dict):
        return value.get(key)
    return getattr(value, key, None)


def _name(value):
    if isinstance(value, str):
        return value.strip() or None
    for key in ("name", "label", "title", "display_name"):
        candidate = _get(value, key)
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()
    return None


def extract_competition_name(match):
    """Extract an explicit competition label; never infer it from team names."""
    for key in ("competition", "competition_name", "league", "tournament"):
        candidate = _name(_get(match, key))
        if candidate:
            return candidate
    return None


def ensure_schema(conn):
    conn.execute("""
        CREATE TABLE IF NOT EXISTS match_competition_backfill (
            match_id TEXT PRIMARY KEY,
            attempt_count INTEGER NOT NULL DEFAULT 0,
            status TEXT NOT NULL,
            last_attempt_at_utc TEXT NOT NULL,
            last_error_type TEXT NOT NULL DEFAULT '',
            competition_name TEXT NOT NULL DEFAULT ''
        )
    """)
    conn.commit()


def select_backfill_rows(conn, limit=DEFAULT_LIMIT):
    tables = {row[0] for row in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'"
    )}
    if "match_competition_backfill" not in tables:
        query = """
            SELECT match_id, match_name, match_date, 0 AS attempt_count
            FROM matches
            WHERE competition_name IS NULL OR trim(competition_name)=''
            ORDER BY match_date ASC, match_id ASC LIMIT ?
        """
    else:
        query = """
            SELECT m.match_id, m.match_name, m.match_date,
                   COALESCE(b.attempt_count, 0) AS attempt_count
            FROM matches m
            LEFT JOIN match_competition_backfill b
              ON CAST(b.match_id AS TEXT)=CAST(m.match_id AS TEXT)
            WHERE (m.competition_name IS NULL OR trim(m.competition_name)='')
              AND (b.match_id IS NULL OR
                   (b.status NOT IN ('SUCCESS','EXHAUSTED')
                    AND b.attempt_count < ?))
            ORDER BY m.match_date ASC, m.match_id ASC LIMIT ?
        """
    if "match_competition_backfill" not in tables:
        rows = conn.execute(query, (int(limit),)).fetchall()
    else:
        rows = conn.execute(query, (MAX_ATTEMPTS, int(limit))).fetchall()
    return [dict(row) if isinstance(row, sqlite3.Row) else {
        "match_id": row[0], "match_name": row[1], "match_date": row[2],
        "attempt_count": row[3],
    } for row in rows]


def _client():
    client = getattr(_thread_local, "client", None)
    if client is None:
        from betclic_api import BetclicClient
        client = BetclicClient(locale="fr", timeout=(5, 15))
        _thread_local.client = client
    return client


def fetch_competition(match_id):
    """Fetch one explicit competition label with a thread-local API client."""
    detail = _client().get_match(int(match_id) if str(match_id).isdigit() else match_id)
    return extract_competition_name(detail)


def _record_attempt(conn, match_id, attempt_count, status, now,
                    error_type="", competition_name=""):
    final_status = status
    if status in {"ERROR", "NO_COMPETITION"} and attempt_count >= MAX_ATTEMPTS:
        final_status = "EXHAUSTED"
    conn.execute("""
        INSERT INTO match_competition_backfill (
            match_id, attempt_count, status, last_attempt_at_utc,
            last_error_type, competition_name
        ) VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(match_id) DO UPDATE SET
            attempt_count=excluded.attempt_count,
            status=excluded.status,
            last_attempt_at_utc=excluded.last_attempt_at_utc,
            last_error_type=excluded.last_error_type,
            competition_name=excluded.competition_name
    """, (str(match_id), int(attempt_count), final_status, now,
          str(error_type or ""), str(competition_name or "")))
    return final_status


def run_backfill(db_path=DB_PATH, limit=DEFAULT_LIMIT, apply=True,
                 fetcher=fetch_competition, now=None, report_path=REPORT_PATH):
    db_path = Path(db_path)
    now = now or datetime.now(timezone.utc).isoformat()
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        if apply:
            ensure_schema(conn)
        total = conn.execute("SELECT COUNT(*) FROM matches").fetchone()[0]
        named_before = conn.execute("""
            SELECT COUNT(*) FROM matches
            WHERE competition_name IS NOT NULL AND trim(competition_name)<>''
        """).fetchone()[0]
        rows = select_backfill_rows(conn, limit)
        results = {}
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
            futures = {pool.submit(fetcher, row["match_id"]): row for row in rows}
            for future in as_completed(futures):
                row = futures[future]
                try:
                    results[str(row["match_id"])] = {
                        "competition_name": future.result(),
                        "error_type": "",
                    }
                except Exception as exc:
                    results[str(row["match_id"])] = {
                        "competition_name": None,
                        "error_type": type(exc).__name__,
                    }

        enriched = no_competition = errors = already_filled = 0
        if apply:
            for row in rows:
                match_id = str(row["match_id"])
                result = results[match_id]
                attempt_count = int(row["attempt_count"]) + 1
                competition = result["competition_name"]
                if competition:
                    updated = conn.execute("""
                        UPDATE matches SET competition_name=?
                        WHERE CAST(match_id AS TEXT)=?
                          AND (competition_name IS NULL OR trim(competition_name)='')
                    """, (competition, match_id)).rowcount
                    if updated:
                        status = "SUCCESS"
                        enriched += 1
                    else:
                        status = "SUCCESS"
                        already_filled += 1
                    _record_attempt(conn, match_id, attempt_count, status, now,
                                    competition_name=competition)
                elif result["error_type"]:
                    errors += 1
                    _record_attempt(conn, match_id, attempt_count, "ERROR", now,
                                    error_type=result["error_type"])
                else:
                    no_competition += 1
                    _record_attempt(conn, match_id, attempt_count, "NO_COMPETITION", now)
            conn.commit()
        else:
            enriched = sum(1 for result in results.values()
                           if result["competition_name"])
            no_competition = sum(1 for result in results.values()
                                 if not result["competition_name"] and not result["error_type"])
            errors = sum(1 for result in results.values() if result["error_type"])

        named_after = conn.execute("""
            SELECT COUNT(*) FROM matches
            WHERE competition_name IS NOT NULL AND trim(competition_name)<>''
        """).fetchone()[0]
        missing_after = total - named_after
        if apply:
            remaining_retryable = conn.execute("""
                SELECT COUNT(*) FROM matches m
                LEFT JOIN match_competition_backfill b
                  ON CAST(b.match_id AS TEXT)=CAST(m.match_id AS TEXT)
                WHERE (m.competition_name IS NULL OR trim(m.competition_name)='')
                  AND (b.match_id IS NULL OR b.status NOT IN ('SUCCESS','EXHAUSTED'))
            """).fetchone()[0]
            exhausted = conn.execute("""
                SELECT COUNT(*) FROM match_competition_backfill b
                JOIN matches m ON CAST(m.match_id AS TEXT)=CAST(b.match_id AS TEXT)
                WHERE (m.competition_name IS NULL OR trim(m.competition_name)='')
                  AND b.status='EXHAUSTED'
            """).fetchone()[0]
        else:
            remaining_retryable = missing_after
            exhausted = 0

    report = {
        "generated_at_utc": now,
        "workflow_run_id": os.getenv("GITHUB_RUN_ID", ""),
        "mode": "APPLY" if apply else "DRY_RUN",
        "total_matches": total,
        "competition_names_before": named_before,
        "competition_names_after": named_after,
        "missing_before": total - named_before,
        "missing_after": missing_after,
        "attempted": len(rows),
        "enriched": enriched,
        "already_filled_concurrently": already_filled,
        "no_competition_returned": no_competition,
        "request_errors": errors,
        "remaining_retryable": remaining_retryable,
        "remaining_exhausted": exhausted,
        "max_attempts_per_match": MAX_ATTEMPTS,
        "max_workers": MAX_WORKERS,
        "writes_policy": "FILL_NULL_COMPETITION_NAME_ONLY" if apply else "NO_DATABASE_WRITES",
    }
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    print("COMPETITION_METADATA_BACKFILL", report)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT)
    parser.add_argument("--db", default=str(DB_PATH))
    args = parser.parse_args()
    if args.limit < 1:
        raise SystemExit("--limit must be positive")
    if args.apply and os.getenv("BETCLIC_COMPETITION_BACKFILL_APPROVED") != "YES":
        raise SystemExit("--apply requires BETCLIC_COMPETITION_BACKFILL_APPROVED=YES")
    run_backfill(db_path=args.db, limit=args.limit, apply=args.apply)


if __name__ == "__main__":
    main()
