"""Export aggregate-only reconciliation metrics; never includes team names or IDs."""
import csv
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

REPORTS = Path("reports")


def read_rows(name):
    path = REPORTS / name
    if not path.is_file():
        raise SystemExit(f"Rapport requis absent: {name}")
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def _similarity_bucket(row):
    try:
        score = min(float(row["best_home_similarity"]), float(row["best_away_similarity"]))
    except (KeyError, TypeError, ValueError):
        return "NON_DISPONIBLE"
    if score < 0.50:
        return "MOINS_DE_0_50"
    if score < 0.65:
        return "DE_0_50_A_0_64"
    if score < 0.80:
        return "DE_0_65_A_0_79"
    return "AU_MOINS_0_80"


def main():
    candidates = read_rows("matches_to_review.csv")
    unmatched = read_rows("unmatched_matches.csv")
    non_evaluable = read_rows("non_evaluable_matches.csv")

    cause_counts = Counter(
        (row.get("diagnostic_reason") or "CAUSE_NON_RENSEIGNEE")
        for row in unmatched
    )
    missing_ids = sum(
        1 for row in non_evaluable
        if row.get("decision") == "IDENTIFIANT_BETCLIC_ABSENT"
    )
    candidate_ids = {
        row.get("betclic_match_id")
        for row in candidates
        if row.get("betclic_match_id")
    }
    best_rejected_provider_counts = Counter(
        row.get("best_rejected_provider") or "NON_DISPONIBLE"
        for row in unmatched
    )
    best_rejected_similarity_buckets = Counter(
        _similarity_bucket(row) for row in unmatched
    )
    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "privacy": "aggregate_only; no team names, match names, provider IDs, or Betclic IDs",
        "candidate_rows": len(candidates),
        "candidate_matches_distinct": len(candidate_ids),
        "unmatched_matches": len(unmatched),
        "unmatched_causes": dict(sorted(cause_counts.items())),
        "best_rejected_provider_counts": dict(sorted(best_rejected_provider_counts.items())),
        "best_rejected_min_team_similarity_buckets": dict(sorted(best_rejected_similarity_buckets.items())),
        "non_evaluable_matches": len(non_evaluable),
        "missing_betclic_ids": missing_ids,
    }
    output = REPORTS / "reconciliation_summary.json"
    output.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\\n",
        encoding="utf-8",
    )
    print("Résumé de rapprochement agrégé créé :", output)
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
