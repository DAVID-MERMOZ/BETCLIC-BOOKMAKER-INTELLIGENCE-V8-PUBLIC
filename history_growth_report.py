"""Track verified historical-data growth using aggregate-only metrics.

The report deliberately excludes fixture names, team names, provider IDs,
Betclic IDs, scores, and all row-level records. Snapshots are persisted in the
private SQLite database so each scheduled run can report a real delta.
"""
import json
import math
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

DB_PATH = Path("data/betclic_history.db")
OUT_PATH = Path("reports/history_growth.json")
COUNT_FIELDS = (
    "unique_betclic_matches",
    "matches_with_odds",
    "odds_rows",
    "provider_result_rows",
    "provider_result_fixtures",
    "confirmed_result_matches",
    "prediction_snapshots",
    "unique_matches_with_prediction",
    "unique_matches_with_valid_prematch_prediction",
    "confirmed_matches_with_prediction",
    "confirmed_matches_with_valid_prematch_prediction",
    "evaluated_prediction_snapshots",
    "unique_matches_with_evaluated_prediction",
    "prematch_matches_kickoff_passed_without_confirmed_result",
    "future_matches_with_valid_prematch_prediction",
)


def _utc(value):
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except (TypeError, ValueError, OverflowError):
        return None


def _valid_probabilities(row):
    try:
        probs = [float(row[k]) for k in ("prob_home", "prob_draw", "prob_away")]
    except (KeyError, TypeError, ValueError, OverflowError):
        return False
    return all(math.isfinite(p) and 0 <= p <= 1 for p in probs) and abs(sum(probs) - 1) <= 0.001


def ensure_schema(conn):
    conn.execute("""
        CREATE TABLE IF NOT EXISTS history_growth_snapshots (
            workflow_run_id TEXT PRIMARY KEY,
            generated_at_utc TEXT NOT NULL,
            unique_betclic_matches INTEGER NOT NULL,
            matches_with_odds INTEGER NOT NULL,
            odds_rows INTEGER NOT NULL,
            provider_result_rows INTEGER NOT NULL,
            provider_result_fixtures INTEGER NOT NULL,
            confirmed_result_matches INTEGER NOT NULL,
            prediction_snapshots INTEGER NOT NULL,
            unique_matches_with_prediction INTEGER NOT NULL,
            unique_matches_with_valid_prematch_prediction INTEGER NOT NULL,
            confirmed_matches_with_prediction INTEGER NOT NULL,
            confirmed_matches_with_valid_prematch_prediction INTEGER NOT NULL,
            evaluated_prediction_snapshots INTEGER NOT NULL,
            unique_matches_with_evaluated_prediction INTEGER NOT NULL,
            prematch_matches_kickoff_passed_without_confirmed_result INTEGER,
            future_matches_with_valid_prematch_prediction INTEGER
        )
    """)
    existing = {row[1] for row in conn.execute("PRAGMA table_info(history_growth_snapshots)")}
    for name in COUNT_FIELDS:
        if name not in existing:
            conn.execute(f"ALTER TABLE history_growth_snapshots ADD COLUMN {name} INTEGER")


def collect_metrics(conn, as_of=None):
    conn.row_factory = sqlite3.Row
    tables = {r["name"] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'")}
    required = {"matches", "odds_history", "provider_results",
                "validated_match_links", "prediction_history"}
    missing = required - tables
    if missing:
        raise RuntimeError("Tables requises absentes: " + ", ".join(sorted(missing)))

    metrics = {}
    metrics["unique_betclic_matches"] = conn.execute(
        "SELECT COUNT(DISTINCT match_id) FROM matches WHERE match_id IS NOT NULL"
    ).fetchone()[0]
    metrics["matches_with_odds"] = conn.execute(
        "SELECT COUNT(DISTINCT match_id) FROM odds_history WHERE match_id IS NOT NULL"
    ).fetchone()[0]
    metrics["odds_rows"] = conn.execute("SELECT COUNT(*) FROM odds_history").fetchone()[0]
    metrics["provider_result_rows"] = conn.execute(
        "SELECT COUNT(*) FROM provider_results").fetchone()[0]
    metrics["provider_result_fixtures"] = conn.execute(
        "SELECT COUNT(*) FROM (SELECT DISTINCT provider, provider_match_id FROM provider_results)"
    ).fetchone()[0]

    link_rows = conn.execute("""
        SELECT betclic_match_id, home_score, away_score
        FROM validated_match_links
        WHERE validation_status='CONFIRMED'
          AND betclic_match_id IS NOT NULL
          AND home_score IS NOT NULL AND away_score IS NOT NULL
    """).fetchall()
    scores = {}
    conflicts = set()
    for row in link_rows:
        key = str(row["betclic_match_id"])
        score = (int(row["home_score"]), int(row["away_score"]))
        if key in scores and scores[key] != score:
            conflicts.add(key)
        else:
            scores.setdefault(key, score)
    confirmed_ids = set(scores) - conflicts
    metrics["confirmed_result_matches"] = len(confirmed_ids)

    predictions = [dict(r) for r in conn.execute("""
        SELECT match_id, generated_at_utc, kickoff_utc,
               prob_home, prob_draw, prob_away, actual_outcome
        FROM prediction_history
        WHERE match_id IS NOT NULL
    """).fetchall()]
    metrics["prediction_snapshots"] = len(predictions)
    prediction_ids = {str(r["match_id"]) for r in predictions}
    valid_prematch_ids = set()
    valid_prematch_kickoffs = {}
    evaluated_ids = set()
    evaluated_rows = 0
    for row in predictions:
        generated = _utc(row["generated_at_utc"])
        kickoff = _utc(row["kickoff_utc"])
        match_id = str(row["match_id"])
        if generated and kickoff and generated < kickoff and _valid_probabilities(row):
            valid_prematch_ids.add(match_id)
            valid_prematch_kickoffs[match_id] = max(
                kickoff, valid_prematch_kickoffs.get(match_id, kickoff))

        if row["actual_outcome"] is not None:
            evaluated_rows += 1
            evaluated_ids.add(str(row["match_id"]))

    metrics["unique_matches_with_prediction"] = len(prediction_ids)
    metrics["unique_matches_with_valid_prematch_prediction"] = len(valid_prematch_ids)
    metrics["confirmed_matches_with_prediction"] = len(confirmed_ids & prediction_ids)
    metrics["confirmed_matches_with_valid_prematch_prediction"] = len(
        confirmed_ids & valid_prematch_ids)
    metrics["evaluated_prediction_snapshots"] = evaluated_rows
    metrics["unique_matches_with_evaluated_prediction"] = len(evaluated_ids)
    as_of_utc = _utc(as_of or datetime.now(timezone.utc).isoformat())
    if as_of_utc is None:
        raise ValueError("Horodatage as_of invalide.")
    metrics["prematch_matches_kickoff_passed_without_confirmed_result"] = len({
        match_id for match_id in valid_prematch_ids
        if valid_prematch_kickoffs[match_id] < as_of_utc
        and match_id not in confirmed_ids
    })
    metrics["future_matches_with_valid_prematch_prediction"] = len({
        match_id for match_id in valid_prematch_ids
        if valid_prematch_kickoffs[match_id] >= as_of_utc
    })
    return metrics


def record_snapshot(conn, run_id, generated_at, metrics):
    ensure_schema(conn)
    previous = conn.execute("""
        SELECT generated_at_utc, unique_betclic_matches, matches_with_odds,
               odds_rows, provider_result_rows, provider_result_fixtures,
               confirmed_result_matches, prediction_snapshots,
               unique_matches_with_prediction,
               unique_matches_with_valid_prematch_prediction,
               confirmed_matches_with_prediction,
               confirmed_matches_with_valid_prematch_prediction,
               evaluated_prediction_snapshots,
               unique_matches_with_evaluated_prediction,
               prematch_matches_kickoff_passed_without_confirmed_result,
               future_matches_with_valid_prematch_prediction
        FROM history_growth_snapshots
        WHERE workflow_run_id<>?
        ORDER BY generated_at_utc DESC LIMIT 1
    """, (str(run_id),)).fetchone()
    columns = ("generated_at_utc",) + COUNT_FIELDS
    values = [generated_at] + [int(metrics[name]) for name in COUNT_FIELDS]
    conn.execute(
        "INSERT OR REPLACE INTO history_growth_snapshots (" +
        ",".join(("workflow_run_id",) + columns) + ") VALUES (" +
        ",".join("?" for _ in range(len(columns) + 1)) + ")",
        [str(run_id)] + values,
    )
    delta = {}
    if previous:
        for index, name in enumerate(COUNT_FIELDS, start=1):
            delta[name] = (int(metrics[name]) - int(previous[index])
                           if previous[index] is not None else None)
    else:
        delta = {name: None for name in COUNT_FIELDS}
    return {
        "generated_at_utc": generated_at,
        "workflow_run_id": str(run_id),
        "source": "private_betclic_sqlite_database",
        "privacy": "aggregate_only; no names, IDs, scores, odds values, or row-level data",
        "metrics": {name: int(metrics[name]) for name in COUNT_FIELDS},
        "delta_since_previous_run": delta,
        "previous_snapshot_at_utc": previous[0] if previous else None,
        "target": {
            "unique_matches_with_valid_prematch_prediction_and_confirmed_result": 2000,
            "current": int(metrics["confirmed_matches_with_valid_prematch_prediction"]),
            "remaining": max(0, 2000 - int(
                metrics["confirmed_matches_with_valid_prematch_prediction"])),
        },
        "result_recovery_backlog": {
            "definition": "pre-match prediction exists; kickoff passed; no human-confirmed result link",
            "matches_awaiting_result_confirmation": int(
                metrics["prematch_matches_kickoff_passed_without_confirmed_result"]),
            "upcoming_matches_with_valid_prematch_prediction": int(
                metrics["future_matches_with_valid_prematch_prediction"]),
            "warning": "Kickoff passed does not prove the fixture finished; never auto-confirm from this count.",
        },
        "integrity": "aggregate_counts_only",
    }


def main(db_path=DB_PATH, output=OUT_PATH, run_id=None, generated_at=None):
    run_id = str(run_id or __import__("os").getenv("GITHUB_RUN_ID") or "local")
    generated_at = generated_at or datetime.now(timezone.utc).isoformat()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        metrics = collect_metrics(conn)
        report = record_snapshot(conn, run_id, generated_at, metrics)
        conn.commit()
        assert conn.execute("PRAGMA quick_check").fetchone()[0] == "ok"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                      encoding="utf-8")
    print("CROISSANCE HISTORIQUE VERIFIEE :", json.dumps(report, ensure_ascii=False, sort_keys=True))
    return report


if __name__ == "__main__":
    main()
