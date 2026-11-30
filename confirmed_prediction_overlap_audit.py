"""Aggregate-only audit of confirmed-result overlap with prediction history.

This is diagnostic only: it never changes predictions, links, or results.
No team names or match identifiers are written to the report.
"""
import csv
import math
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

DB_PATH = Path("data/betclic_history.db")
OUT_PATH = Path("reports/confirmed_prediction_overlap.csv")
FIELDS = [
    "confirmed_link_rows", "confirmed_match_ids", "conflicting_score_match_ids", "non_conflicting_confirmed_match_ids",
    "confirmed_match_ids_with_prediction", "prediction_snapshots_on_confirmed_ids",
    "already_evaluated_snapshots", "pending_snapshots_on_confirmed_ids",
    "strictly_prematch_valid_probability_snapshots",
    "confirmed_ids_without_prediction", "audit_status",
]


def _parse_utc(value):
    if not value:
        return None
    try:
        stamp = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if stamp.tzinfo is None:
            stamp = stamp.replace(tzinfo=timezone.utc)
        return stamp.astimezone(timezone.utc)
    except (TypeError, ValueError, OverflowError):
        return None


def _valid_probabilities(row):
    values = []
    for key in ("prob_home", "prob_draw", "prob_away"):
        try:
            value = float(row[key])
        except (KeyError, TypeError, ValueError, OverflowError):
            return False
        if not math.isfinite(value) or not 0 <= value <= 1:
            return False
        values.append(value)
    return abs(sum(values) - 1.0) <= 0.001


def build_audit(conn):
    # Missing tables mean unavailable data, not zero records.
    conn.row_factory = sqlite3.Row
    tables = {
        row["name"] for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
    }
    required = {"validated_match_links", "prediction_history"}
    if not required.issubset(tables):
        return {
            "confirmed_link_rows": None,
            "confirmed_match_ids": None,
            "conflicting_score_match_ids": None,
            "non_conflicting_confirmed_match_ids": None,
            "confirmed_match_ids_with_prediction": None,
            "prediction_snapshots_on_confirmed_ids": None,
            "already_evaluated_snapshots": None,
            "pending_snapshots_on_confirmed_ids": None,
            "strictly_prematch_valid_probability_snapshots": None,
            "confirmed_ids_without_prediction": None,
            "audit_status": "TABLES_MISSING",
        }

    link_rows = conn.execute("""
        SELECT betclic_match_id, home_score, away_score
        FROM validated_match_links
        WHERE validation_status='CONFIRMED'
          AND betclic_match_id IS NOT NULL
          AND home_score IS NOT NULL AND away_score IS NOT NULL
    """).fetchall()
    scores = {}
    conflicting = set()
    for match_id, home, away in link_rows:
        key = str(match_id)
        score = (int(home), int(away))
        if key in scores and scores[key] != score:
            conflicting.add(key)
        else:
            scores.setdefault(key, score)

    confirmed_ids = set(scores)
    # Never associate predictions with IDs whose confirmed providers disagree.
    eligible_ids = confirmed_ids - conflicting
    prediction_rows = []
    if eligible_ids:
        prediction_rows = [
            dict(row) for row in conn.execute("""
                SELECT match_id, generated_at_utc, kickoff_utc,
                       prob_home, prob_draw, prob_away,
                       actual_outcome, actual_home_score, actual_away_score
                FROM prediction_history
            """).fetchall()
            if str(row["match_id"]) in eligible_ids
        ]

    ids_with_prediction = {str(row["match_id"]) for row in prediction_rows}
    eligible = 0
    for row in prediction_rows:
        generated = _parse_utc(row["generated_at_utc"])
        kickoff = _parse_utc(row["kickoff_utc"])
        if generated and kickoff and generated < kickoff and _valid_probabilities(row):
            eligible += 1

    evaluated = sum(row["actual_outcome"] is not None for row in prediction_rows)
    pending = len(prediction_rows) - evaluated
    status = "OK" if confirmed_ids else "NO_CONFIRMED_MATCH_IDS"
    return {
        "confirmed_link_rows": len(link_rows),
        "confirmed_match_ids": len(confirmed_ids),
        "conflicting_score_match_ids": len(conflicting),
        "non_conflicting_confirmed_match_ids": len(eligible_ids),
        "confirmed_match_ids_with_prediction": len(ids_with_prediction),
        "prediction_snapshots_on_confirmed_ids": len(prediction_rows),
        "already_evaluated_snapshots": evaluated,
        "pending_snapshots_on_confirmed_ids": pending,
        "strictly_prematch_valid_probability_snapshots": eligible,
        "confirmed_ids_without_prediction": len(eligible_ids - ids_with_prediction),
        "audit_status": status,
    }


def main(db_path=DB_PATH, output=OUT_PATH):
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        result = build_audit(conn)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerow(result)
    print("AUDIT AGREGÉ CONFIRMED/PREDICTIONS :", result)
    return result


if __name__ == "__main__":
    main()
