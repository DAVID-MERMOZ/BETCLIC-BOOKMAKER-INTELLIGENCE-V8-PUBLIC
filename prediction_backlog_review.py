"""Build a private, read-only review queue for past pre-match predictions.

The report links prediction IDs to existing candidate rows only. It never
confirms a result or writes to SQLite. Human source validation remains required.
"""
import argparse
import csv
import math
import sqlite3
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

DB_PATH = Path("data/betclic_history.db")
REGISTRY_PATH = Path("reports/match_validation_registry.csv")
OUTPUT_PATH = Path("reports/prediction_backlog_review.csv")
HIGH_SIMILARITY = 0.95
MAX_DELTA_HOURS = 6.0
FIELDS = [
    "match_id", "match_name", "kickoff_utc", "prediction_names_seen",
    "prediction_kickoffs_seen", "identity_conflict_reasons", "prediction_snapshots",
    "valid_prematch_snapshots", "candidate_id", "provider", "provider_match_id",
    "provider_match", "provider_date", "score", "home_similarity",
    "away_similarity", "date_delta_hours", "candidate_score",
    "validation_status", "review_priority", "qualifying_provider_count",
    "qualifying_score_count", "action",
]


def parse_utc(value):
    if not value:
        return None
    try:
        stamp = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if stamp.tzinfo is None:
            stamp = stamp.replace(tzinfo=timezone.utc)
        return stamp.astimezone(timezone.utc)
    except (TypeError, ValueError, OverflowError):
        return None


def valid_probabilities(row):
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


def read_registry(path):
    path = Path(path)
    if not path.is_file():
        # Registry indisponible: produire le backlog sans candidats, sans bloquer
        # la collecte ni inventer de correspondances.
        return []
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def build_backlog(conn, registry_rows, as_of=None):
    conn.row_factory = sqlite3.Row
    now = parse_utc(as_of) if as_of else datetime.now(timezone.utc)
    if now is None:
        raise ValueError("Horodatage as_of invalide.")

    tables = {r["name"] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'"
    )}
    if not {"prediction_history", "validated_match_links"}.issubset(tables):
        raise RuntimeError("Tables requises absentes; backlog non calculable.")

    confirmed_ids = {
        str(row["betclic_match_id"])
        for row in conn.execute("""
            SELECT betclic_match_id FROM validated_match_links
            WHERE validation_status='CONFIRMED'
              AND betclic_match_id IS NOT NULL
              AND home_score IS NOT NULL AND away_score IS NOT NULL
        """)
    }

    grouped = defaultdict(list)
    for row in conn.execute("""
        SELECT match_id, match_name, kickoff_utc, generated_at_utc,
               prob_home, prob_draw, prob_away
        FROM prediction_history
        WHERE match_id IS NOT NULL
    """):
        grouped[str(row["match_id"])].append(dict(row))

    candidates_by_match = defaultdict(list)
    for row in registry_rows:
        match_id = str(row.get("betclic_match_id") or "")
        if match_id:
            candidates_by_match[match_id].append(row)

    output = []
    for match_id, predictions in grouped.items():
        valid = []
        for row in predictions:
            generated = parse_utc(row.get("generated_at_utc"))
            kickoff = parse_utc(row.get("kickoff_utc"))
            if generated and kickoff and generated < kickoff and valid_probabilities(row):
                valid.append((generated, kickoff, row))
        if not valid:
            continue
        kickoffs = {parse_utc(row.get("kickoff_utc")) for row in predictions}
        names = {str(row.get("match_name") or "").strip() for row in predictions}
        kickoff = max((x for x in kickoffs if x is not None), default=None)
        if kickoff is None or kickoff >= now or match_id in confirmed_ids:
            continue

        # Keep the exact identity variants visible for human diagnosis; never
        # normalize or auto-join conflicting prediction IDs in this report.
        names_seen = " || ".join(sorted(name for name in names if name))
        kickoffs_seen = " || ".join(sorted(
            stamp.isoformat() for stamp in kickoffs if stamp is not None
        ))
        conflict_reasons = []
        if len(names) != 1:
            conflict_reasons.append("MULTIPLE_MATCH_NAMES")
        if len(kickoffs) != 1:
            conflict_reasons.append("MULTIPLE_OR_INVALID_KICKOFFS")
        identity_conflict_reasons = ";".join(conflict_reasons)
        inconsistent = bool(identity_conflict_reasons)
        base = predictions[0]
        candidates = candidates_by_match.get(match_id, [])
        scored = []
        qualifying = []
        for candidate in candidates:
            try:
                hs = float(candidate.get("home_similarity") or 0)
                aws = float(candidate.get("away_similarity") or 0)
                delta = abs(float(candidate.get("date_delta_hours") or "inf"))
            except (TypeError, ValueError):
                hs, aws, delta = 0.0, 0.0, float("inf")
            scored.append((candidate, hs, aws, delta))
            if (candidate.get("validation_status") == "PENDING"
                    and hs >= HIGH_SIMILARITY and aws >= HIGH_SIMILARITY
                    and delta <= MAX_DELTA_HOURS):
                qualifying.append(candidate)

        providers = {r.get("provider") for r in qualifying if r.get("provider")}
        scores = {r.get("score") for r in qualifying if r.get("score")}
        if inconsistent:
            priority = "IDENTITE_PREDICTION_INCOHERENTE"
        elif len(providers) >= 2 and len(scores) == 1:
            priority = "MULTI_SOURCE_SCORE_AGREEMENT_REVIEW"
        elif len(providers) >= 2 and len(scores) > 1:
            priority = "MULTI_SOURCE_SCORE_CONFLICT"
        elif len(providers) == 1:
            priority = "SINGLE_SOURCE_EXTERNAL_CHECK"
        elif candidates:
            priority = "CANDIDATE_BELOW_STRICT_REVIEW_GATE"
        else:
            priority = "NO_PROVIDER_CANDIDATE"

        if not scored:
            output.append({
                "match_id": match_id,
                "match_name": base.get("match_name") or "",
                "kickoff_utc": kickoff.isoformat(),
                "prediction_names_seen": names_seen,
                "prediction_kickoffs_seen": kickoffs_seen,
                "identity_conflict_reasons": identity_conflict_reasons,
                "prediction_snapshots": len(predictions),
                "valid_prematch_snapshots": len(valid),
                "review_priority": priority,
                "qualifying_provider_count": len(providers),
                "qualifying_score_count": len(scores),
                "action": "SOURCE_REVIEW_REQUIRED; NO_AUTOMATIC_CONFIRMATION",
            })
            continue

        for candidate, hs, aws, delta in scored:
            output.append({
                "match_id": match_id,
                "match_name": base.get("match_name") or "",
                "kickoff_utc": kickoff.isoformat(),
                "prediction_names_seen": names_seen,
                "prediction_kickoffs_seen": kickoffs_seen,
                "identity_conflict_reasons": identity_conflict_reasons,
                "prediction_snapshots": len(predictions),
                "valid_prematch_snapshots": len(valid),
                "candidate_id": candidate.get("candidate_id", ""),
                "provider": candidate.get("provider", ""),
                "provider_match_id": candidate.get("provider_match_id", ""),
                "provider_match": candidate.get("provider_match", ""),
                "provider_date": candidate.get("provider_date", ""),
                "score": candidate.get("score", ""),
                "home_similarity": candidate.get("home_similarity", ""),
                "away_similarity": candidate.get("away_similarity", ""),
                "date_delta_hours": candidate.get("date_delta_hours", ""),
                "candidate_score": candidate.get("candidate_score", ""),
                "validation_status": candidate.get("validation_status", ""),
                "review_priority": priority,
                "qualifying_provider_count": len(providers),
                "qualifying_score_count": len(scores),
                "action": "SOURCE_REVIEW_REQUIRED; NO_AUTOMATIC_CONFIRMATION",
            })

    return sorted(output, key=lambda r: (
        r.get("review_priority") not in (
            "MULTI_SOURCE_SCORE_AGREEMENT_REVIEW",
            "MULTI_SOURCE_SCORE_CONFLICT",
            "SINGLE_SOURCE_EXTERNAL_CHECK",
        ),
        r.get("kickoff_utc", ""),
        r.get("match_name", ""),
        r.get("provider", ""),
    ))


def main(db_path=DB_PATH, registry_path=REGISTRY_PATH,
         output_path=OUTPUT_PATH, as_of=None):
    registry = read_registry(registry_path)
    with sqlite3.connect(db_path) as conn:
        rows = build_backlog(conn, registry, as_of=as_of)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    unique = {row["match_id"] for row in rows}
    priorities = {}
    for row in rows:
        priorities[row["review_priority"]] = priorities.get(row["review_priority"], 0) + 1
    print({
        "private_prediction_backlog_report": str(output_path),
        "unique_matches": len(unique),
        "candidate_rows": len(rows),
        "priority_rows": priorities,
        "automatic_confirmations": 0,
        "source": "private prediction history + human validation registry",
    })
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--as-of", default=None)
    args = parser.parse_args()
    main(as_of=args.as_of)
