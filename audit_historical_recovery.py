"""Read-only diagnostic for recovering archived Betclic prediction results.

This tool never writes to the SQLite database and never confirms a match link.
It exports candidate evidence for manual review only.
"""
import csv
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from match_results_report import (
    split_teams, similarity, squad_compatible, parse_date,
)

DB = Path("data/betclic_history.db")
OUT = Path("reports/historical_recovery_audit")
MAX_HOURS = 12
MIN_SIM = 0.80


def main(now_utc=None):
    now_utc = now_utc or datetime.now(timezone.utc)
    if now_utc.tzinfo is None:
        now_utc = now_utc.replace(tzinfo=timezone.utc)
    now_utc = now_utc.astimezone(timezone.utc)
    if not DB.is_file():
        raise SystemExit("Private SQLite database is missing.")
    uri = f"file:{DB.resolve().as_posix()}?mode=ro"
    with sqlite3.connect(uri, uri=True) as conn:
        conn.row_factory = sqlite3.Row
        predictions = conn.execute("""
            SELECT match_id, match_name, kickoff_utc, COUNT(*) AS prediction_rows
            FROM prediction_history
            WHERE actual_outcome IS NULL
            GROUP BY match_id, match_name, kickoff_utc
            ORDER BY kickoff_utc
        """).fetchall()
        canonical = conn.execute("""
            SELECT match_id, match_name, match_date
            FROM matches
            WHERE lower(sport)='football' AND match_id IS NOT NULL
        """).fetchall()
        provider_rows = conn.execute("""
            SELECT provider, provider_match_id, competition_code, competition_name,
                   utc_date, home_team, away_team, home_score, away_score, status
            FROM provider_results
            WHERE provider IN ('football-data.org', 'sportscore', 'espn')
              AND upper(status)='FINISHED'
              AND home_score IS NOT NULL AND away_score IS NOT NULL
        """).fetchall()
        link_columns = {r["name"] for r in conn.execute(
            "PRAGMA table_info(validated_match_links)"
        )}
        required = {"betclic_match_id", "home_score", "away_score", "validation_status"}
        confirmed = []
        if required.issubset(link_columns):
            optional = [c for c in ("betclic_match", "betclic_date") if c in link_columns]
            fields = ["betclic_match_id", "home_score", "away_score"] + optional
            confirmed = conn.execute(
                "SELECT " + ", ".join(fields) +
                " FROM validated_match_links WHERE validation_status='CONFIRMED' "
                "AND home_score IS NOT NULL AND away_score IS NOT NULL"
            ).fetchall()

    canonical_parsed = []
    for r in canonical:
        h, a = split_teams(r["match_name"] or "")
        dt = parse_date(r["match_date"])
        if h and a and dt:
            canonical_parsed.append((str(r["match_id"]), r["match_name"], dt, h, a))

    providers = []
    for r in provider_rows:
        dt = parse_date(r["utc_date"])
        if dt:
            providers.append((r, dt))

    confirmed_parsed = []
    for r in confirmed:
        if "betclic_match" not in r.keys() or "betclic_date" not in r.keys():
            continue
        h, a = split_teams(r["betclic_match"] or "")
        dt = parse_date(r["betclic_date"])
        if h and a and dt:
            confirmed_parsed.append((r, h, a, dt))

    detail = []
    summary = {
        "archived_prediction_match_ids": len({str(r["match_id"]) for r in predictions}),
        "archive_rows_examined": len(predictions),
        "canonical_fixture_candidates": 0,
        "confirmed_score_candidates": 0,
        "provider_score_candidates": 0,
        "high_confidence_provider_candidates": 0,
        "no_provider_candidate": 0,
        "ambiguous_archive_fixtures": 0,
        "invalid_archive_fixtures": 0,
        "past_prediction_fixtures_reviewed": 0,
        "past_prediction_rows_reviewed": 0,
        "future_prediction_fixtures_excluded": 0,
        "future_prediction_rows_excluded": 0,
        "database_write_operations": 0,
    }

    for p in predictions:
        archive_id = str(p["match_id"])
        home, away = split_teams(p["match_name"] or "")
        kickoff = parse_date(p["kickoff_utc"])
        base = {
            "archive_match_id": archive_id,
            "archive_match": p["match_name"] or "",
            "archive_kickoff_utc": p["kickoff_utc"] or "",
            "prediction_rows": p["prediction_rows"],
        }
        if not home or not away or not kickoff:
            summary["invalid_archive_fixtures"] += 1
            detail.append({**base, "evidence_type": "ARCHIVE_INVALID",
                           "candidate_id": "", "candidate_match": "", "candidate_date": "",
                           "provider": "", "score": "", "home_similarity": "",
                           "away_similarity": "", "date_delta_hours": "",
                           "classification": "FORMAT_OR_DATE_INVALID"})
            continue

        if kickoff > now_utc:
            summary["future_prediction_fixtures_excluded"] += 1
            summary["future_prediction_rows_excluded"] += int(p["prediction_rows"] or 0)
            detail.append({**base, "evidence_type": "FUTURE_PREDICTION_NOT_ELIGIBLE",
                "candidate_id": "", "candidate_match": "", "candidate_date": "",
                "provider": "", "score": "", "home_similarity": "",
                "away_similarity": "", "date_delta_hours": "",
                "classification": "UPCOMING_FIXTURE_EXCLUDED_FROM_RESULT_RECOVERY"})
            continue

        summary["past_prediction_fixtures_reviewed"] += 1
        summary["past_prediction_rows_reviewed"] += int(p["prediction_rows"] or 0)
        canonical_hits = []
        for cid, cname, dt, ch, ca in canonical_parsed:
            delta = abs((kickoff - dt).total_seconds()) / 3600
            hs, aws = similarity(home, ch), similarity(away, ca)
            if delta <= 6 and squad_compatible(home, ch) and squad_compatible(away, ca) and hs >= .95 and aws >= .95:
                canonical_hits.append((cid, cname, dt, hs, aws, delta))
        summary["canonical_fixture_candidates"] += len(canonical_hits)
        if len({x[0] for x in canonical_hits}) > 1:
            summary["ambiguous_archive_fixtures"] += 1

        if canonical_hits:
            for cid, cname, dt, hs, aws, delta in canonical_hits:
                detail.append({**base, "evidence_type": "CANONICAL_FIXTURE",
                    "candidate_id": cid, "candidate_match": cname,
                    "candidate_date": dt.isoformat(), "provider": "",
                    "score": "", "home_similarity": round(hs, 4),
                    "away_similarity": round(aws, 4), "date_delta_hours": round(delta, 2),
                    "classification": "UNIQUE_CANONICAL_CANDIDATE" if len({x[0] for x in canonical_hits}) == 1 else "AMBIGUOUS_CANONICAL_CANDIDATE"})

        for r, ch, ca, dt in confirmed_parsed:
            delta = abs((kickoff - dt).total_seconds()) / 3600
            hs, aws = similarity(home, ch), similarity(away, ca)
            if delta <= 6 and squad_compatible(home, ch) and squad_compatible(away, ca) and hs >= .95 and aws >= .95:
                summary["confirmed_score_candidates"] += 1
                detail.append({**base, "evidence_type": "HUMAN_CONFIRMED_LINK_METADATA",
                    "candidate_id": str(r["betclic_match_id"]), "candidate_match": r["betclic_match"],
                    "candidate_date": dt.isoformat(), "provider": "validated_match_links",
                    "score": f'{r["home_score"]}-{r["away_score"]}',
                    "home_similarity": round(hs, 4), "away_similarity": round(aws, 4),
                    "date_delta_hours": round(delta, 2), "classification": "MANUALLY_CONFIRMED_LINK_CANDIDATE"})

        provider_hits = []
        for r, dt in providers:
            delta = abs((kickoff - dt).total_seconds()) / 3600
            if delta > MAX_HOURS:
                continue
            hs, aws = similarity(home, r["home_team"]), similarity(away, r["away_team"])
            if not squad_compatible(home, r["home_team"]) or not squad_compatible(away, r["away_team"]):
                continue
            if hs < MIN_SIM or aws < MIN_SIM:
                continue
            rank_score = .45 * hs + .45 * aws + .10 * max(0, 1 - delta / MAX_HOURS)
            provider_hits.append((rank_score, r, dt, hs, aws, delta))
        provider_hits.sort(key=lambda x: (-x[0], x[5]))
        if not provider_hits:
            summary["no_provider_candidate"] += 1
        for rank_score, r, dt, hs, aws, delta in provider_hits[:5]:
            summary["provider_score_candidates"] += 1
            strong = rank_score >= .94 and hs >= .95 and aws >= .95 and delta <= 6
            if strong:
                summary["high_confidence_provider_candidates"] += 1
            detail.append({**base, "evidence_type": "EXTERNAL_PROVIDER_RESULT",
                "candidate_id": str(r["provider_match_id"]),
                "candidate_match": f'{r["home_team"]} - {r["away_team"]}',
                "candidate_date": r["utc_date"], "provider": r["provider"],
                "score": f'{r["home_score"]}-{r["away_score"]}',
                "home_similarity": round(hs, 4), "away_similarity": round(aws, 4),
                "date_delta_hours": round(delta, 2), "classification":
                    "HIGH_CONFIDENCE_CANDIDATE_MANUAL_CHECK" if strong else "POSSIBLE_CANDIDATE_MANUAL_CHECK"})

    OUT.mkdir(parents=True, exist_ok=True)
    fields = ["archive_match_id", "archive_match", "archive_kickoff_utc", "prediction_rows",
              "evidence_type", "candidate_id", "candidate_match", "candidate_date", "provider",
              "score", "home_similarity", "away_similarity", "date_delta_hours", "classification"]
    with (OUT / "historical_recovery_candidates.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(detail)
    (OUT / "historical_recovery_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("HISTORICAL_RECOVERY_AUDIT_SUMMARY", json.dumps(summary, ensure_ascii=False))
    print("READ_ONLY_AUDIT_COMPLETE; NO LINKS CONFIRMED; NO DATABASE WRITES")


if __name__ == "__main__":
    main()
