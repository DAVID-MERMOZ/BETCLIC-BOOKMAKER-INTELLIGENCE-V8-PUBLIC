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
    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "privacy": "aggregate_only; no team names, match names, provider IDs, or Betclic IDs",
        "candidate_rows": len(candidates),
        "candidate_matches_distinct": len(candidate_ids),
        "unmatched_matches": len(unmatched),
        "unmatched_causes": dict(sorted(cause_counts.items())),
        "non_evaluable_matches": len(non_evaluable),
        "missing_betclic_ids": missing_ids,
    }
    output = REPORTS / "reconciliation_summary.json"
    output.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print("Résumé de rapprochement agrégé créé :", output)
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
