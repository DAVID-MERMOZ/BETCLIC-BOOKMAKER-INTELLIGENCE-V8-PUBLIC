"""Conservatively reconcile imported prediction snapshots to confirmed scores.

Read-only by default. --apply requires BETCLIC_RECONCILIATION_APPROVED=YES.
Only unique, ordered home/away name + kickoff matches to canonical matches are
considered. Only a single non-conflicting CONFIRMED score is applied.
"""
import argparse
from collections import Counter
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from match_results_report import (
    split_teams, similarity, squad_compatible, parse_date,
)

DB_PATH = Path("data/betclic_history.db")
MAX_DELTA_HOURS = 6
MIN_TEAM_SIMILARITY = 0.95


def _outcome(home, away):
    return "HOME" if home > away else "AWAY" if home < away else "DRAW"


def reconcile(db_path=DB_PATH, apply=False):
    if apply and os.getenv("BETCLIC_RECONCILIATION_APPROVED") != "YES":
        raise SystemExit("--apply requires BETCLIC_RECONCILIATION_APPROVED=YES")

    uri = f"file:{Path(db_path).resolve().as_posix()}?mode=ro"
    with sqlite3.connect(uri, uri=True) as conn:
        conn.row_factory = sqlite3.Row
        predictions = conn.execute("""
            SELECT DISTINCT match_id, match_name, kickoff_utc
            FROM prediction_history
            WHERE actual_outcome IS NULL
        """).fetchall()
        pending_rows_by_id = {
            str(match_id): count for match_id, count in conn.execute("""
                SELECT match_id, COUNT(*)
                FROM prediction_history
                WHERE actual_outcome IS NULL
                GROUP BY match_id
            """)
        }
        canonical = conn.execute("""
            SELECT match_id, match_name, match_date
            FROM matches
            WHERE lower(sport)='football' AND match_id IS NOT NULL
        """).fetchall()
        link_columns = {
            row["name"] for row in conn.execute("PRAGMA table_info(validated_match_links)")
        }
        optional_link_fields = [
            field for field in ("betclic_match", "betclic_date")
            if field in link_columns
        ]
        link_select = ", ".join(
            ["betclic_match_id", "home_score", "away_score"] + optional_link_fields
        )
        confirmed_rows = conn.execute(
            f"SELECT {link_select} FROM validated_match_links "
            "WHERE validation_status='CONFIRMED' "
            "AND home_score IS NOT NULL AND away_score IS NOT NULL"
        ).fetchall()

    canonical_by_id = {}
    for row in canonical:
        key = str(row["match_id"])
        name = row["match_name"] or ""
        dt = parse_date(row["match_date"])
        home, away = split_teams(name)
        if home and away and dt:
            canonical_by_id.setdefault(key, []).append((home, away, dt))

    # Treat IDs as a useful hint, not as proof that two rows describe the
    # same fixture. When the human-validated link includes teams and kickoff,
    # independently resolve that fixture and require a unique result. This
    # prevents a reused/stale Betclic ID from attaching a score to the wrong
    # canonical match. If metadata is absent, retain the exact-ID fallback.
    score_candidates = {}
    confirmed_link_metadata = Counter()
    direct_id_links = 0
    fixture_bridge_links = 0
    ambiguous_confirmed_links = 0
    unmatched_confirmed_links = 0
    for row in confirmed_rows:
        link_id = str(row["betclic_match_id"])
        score = (int(row["home_score"]), int(row["away_score"]))
        link_name = row["betclic_match"] if "betclic_match" in row.keys() else ""
        link_date = row["betclic_date"] if "betclic_date" in row.keys() else ""
        link_home, link_away = split_teams(link_name or "")
        link_kickoff = parse_date(link_date)

        if link_home and link_away and link_kickoff:
            confirmed_link_metadata['with_fixture_metadata'] += 1
        else:
            confirmed_link_metadata['without_fixture_metadata'] += 1

        if link_home and link_away and link_kickoff:
            candidates = {}
            for canonical_id, variants in canonical_by_id.items():
                for canonical_home, canonical_away, canonical_dt in variants:
                    delta = abs((link_kickoff - canonical_dt).total_seconds()) / 3600
                    if delta > MAX_DELTA_HOURS:
                        continue
                    if not squad_compatible(link_home, canonical_home) or not squad_compatible(link_away, canonical_away):
                        continue
                    ordered = (
                        similarity(link_home, canonical_home) >= MIN_TEAM_SIMILARITY
                        and similarity(link_away, canonical_away) >= MIN_TEAM_SIMILARITY
                    )
                    reversed_order = (
                        similarity(link_home, canonical_away) >= MIN_TEAM_SIMILARITY
                        and similarity(link_away, canonical_home) >= MIN_TEAM_SIMILARITY
                    )
                    if ordered or reversed_order:
                        orientations = candidates.setdefault(canonical_id, set())
                        if ordered:
                            orientations.add("ordered")
                        if reversed_order:
                            orientations.add("reversed")

            # Allow provider home/away orientation to differ only when the
            # ordered or reversed fixture is uniquely identified. Scores are
            # converted to canonical orientation before conflict checks.
            if link_id in candidates:
                direct_id_links += 1
            elif len(candidates) == 1:
                fixture_bridge_links += 1
            elif len(candidates) > 1:
                ambiguous_confirmed_links += 1
            else:
                unmatched_confirmed_links += 1
        elif link_id in canonical_by_id:
            candidates = {link_id: {"ordered"}}
            direct_id_links += 1
        else:
            candidates = {}
            unmatched_confirmed_links += 1

        if len(candidates) == 1:
            canonical_id, orientations = next(iter(candidates.items()))
            if len(orientations) == 1:
                canonical_score = score[::-1] if "reversed" in orientations else score
                score_candidates.setdefault(canonical_id, set()).add(canonical_score)
            else:
                ambiguous_confirmed_links += 1

    # Conflicting confirmed scores remain excluded, including conflicts that
    # arrive through different legacy IDs which resolve to the same fixture.
    scores = {
        key: next(iter(values))
        for key, values in score_candidates.items()
        if len(values) == 1
    }
    conflicting_canonical_scores = sum(
        1 for values in score_candidates.values() if len(values) > 1
    )

    # Direct fallback: some human-confirmed Betclic fixtures have complete
    # team/kickoff metadata but no canonical provider match row. Match those
    # predictions directly to the confirmed fixture, still requiring ordered
    # teams in either home/away orientation, >=95% similarity, <=6h kickoff delta, and a unique score.
    # Duplicate provider links for the same teams/date/score collapse; score
    # conflicts for the same fixture remain excluded.
    direct_fixture_rows = []
    for row in confirmed_rows:
        link_name = row["betclic_match"] if "betclic_match" in row.keys() else ""
        link_date = row["betclic_date"] if "betclic_date" in row.keys() else ""
        link_home, link_away = split_teams(link_name or "")
        link_kickoff = parse_date(link_date)
        if link_home and link_away and link_kickoff:
            direct_fixture_rows.append((
                link_home, link_away, link_kickoff,
                (int(row["home_score"]), int(row["away_score"]))
            ))

    # One archived ID must describe one consistent fixture across its snapshots.
    prediction_fixtures = {}
    for row in predictions:
        key = str(row["match_id"])
        name = row["match_name"] or ""
        dt = parse_date(row["kickoff_utc"])
        home, away = split_teams(name)
        if not home or not away or not dt:
            prediction_fixtures.setdefault(key, set()).add(None)
        else:
            prediction_fixtures.setdefault(key, set()).add((home, away, dt))

    mapped = {}
    ambiguous = invalid = no_candidate = no_confirmed_score = 0
    prediction_diagnostics = Counter()
    for archive_id, fixtures in prediction_fixtures.items():
        if len(fixtures) != 1 or None in fixtures:
            ambiguous += 1
            prediction_diagnostics['INVALID_OR_INCONSISTENT_ARCHIVE_FIXTURE'] += 1
            continue
        home, away, kickoff = next(iter(fixtures))
        candidates = {}
        date_candidates = squad_candidates = similarity_candidates = 0
        for canonical_id, variants in canonical_by_id.items():
            for canonical_home, canonical_away, canonical_dt in variants:
                delta = abs((kickoff - canonical_dt).total_seconds()) / 3600
                if delta > MAX_DELTA_HOURS:
                    continue
                date_candidates += 1
                if not squad_compatible(home, canonical_home) or not squad_compatible(away, canonical_away):
                    continue
                squad_candidates += 1
                ordered = (
                    similarity(home, canonical_home) >= MIN_TEAM_SIMILARITY
                    and similarity(away, canonical_away) >= MIN_TEAM_SIMILARITY
                )
                reversed_order = (
                    similarity(home, canonical_away) >= MIN_TEAM_SIMILARITY
                    and similarity(away, canonical_home) >= MIN_TEAM_SIMILARITY
                )
                if ordered or reversed_order:
                    similarity_candidates += 1
                    orientations = candidates.setdefault(canonical_id, set())
                    if ordered:
                        orientations.add("ordered")
                    if reversed_order:
                        orientations.add("reversed")
        if len(candidates) != 1:
            if candidates:
                ambiguous += 1
                prediction_diagnostics['MULTIPLE_CANONICAL_FIXTURES'] += 1
            else:
                no_candidate += 1
                if date_candidates == 0:
                    prediction_diagnostics['NO_CANONICAL_FIXTURE_WITHIN_6H'] += 1
                elif squad_candidates == 0:
                    prediction_diagnostics['SQUAD_PROFILE_MISMATCH'] += 1
                elif similarity_candidates == 0:
                    prediction_diagnostics['TEAM_SIMILARITY_BELOW_95_PERCENT'] += 1
                else:
                    prediction_diagnostics['NO_UNIQUE_CANONICAL_MATCH'] += 1
            continue
        canonical_id, orientations = next(iter(candidates.items()))
        if len(orientations) != 1:
            ambiguous += 1
            prediction_diagnostics['HOME_AWAY_ORIENTATION_AMBIGUOUS'] += 1
            continue
        if canonical_id not in scores:
            no_confirmed_score += 1
            prediction_diagnostics['UNIQUE_CANONICAL_FIXTURE_WITHOUT_CONFIRMED_SCORE'] += 1
            continue
        canonical_score = scores[canonical_id]
        prediction_score = canonical_score[::-1] if "reversed" in orientations else canonical_score
        mapped[archive_id] = (canonical_id, prediction_score)

    direct_fixture_mapped = 0
    direct_fixture_conflicts = 0
    for archive_id, fixtures in prediction_fixtures.items():
        if archive_id in mapped or len(fixtures) != 1 or None in fixtures:
            continue
        home, away, kickoff = next(iter(fixtures))
        fixture_score_map = {}
        for link_home, link_away, link_kickoff, score in direct_fixture_rows:
            delta = abs((kickoff - link_kickoff).total_seconds()) / 3600
            if delta > MAX_DELTA_HOURS:
                continue
            if not squad_compatible(home, link_home) or not squad_compatible(away, link_away):
                continue
            ordered = (
                similarity(home, link_home) >= MIN_TEAM_SIMILARITY
                and similarity(away, link_away) >= MIN_TEAM_SIMILARITY
            )
            reversed_order = (
                similarity(home, link_away) >= MIN_TEAM_SIMILARITY
                and similarity(away, link_home) >= MIN_TEAM_SIMILARITY
            )
            if ordered == reversed_order:
                # Reject no-match and cases where both orientations appear valid.
                continue
            prediction_score = score[::-1] if reversed_order else score
            fixture_key = (
                tuple(sorted((link_home.casefold().strip(), link_away.casefold().strip()))),
                link_kickoff.date().isoformat(),
            )
            fixture_score_map.setdefault(fixture_key, set()).add(prediction_score)

        valid_fixtures = {
            key: next(iter(score_set))
            for key, score_set in fixture_score_map.items()
            if len(score_set) == 1
        }
        if any(len(score_set) > 1 for score_set in fixture_score_map.values()):
            direct_fixture_conflicts += 1
            continue
        if len(valid_fixtures) == 1:
            score = next(iter(valid_fixtures.values()))
            # Store the archive ID as the evaluation target. The canonical
            # fixture is absent by definition; the confirmed human link is
            # the source of the verified score.
            mapped[archive_id] = (archive_id, score)
            direct_fixture_mapped += 1
        elif len(valid_fixtures) > 1:
            ambiguous += 1

    updated = 0
    if apply and mapped:
        with sqlite3.connect(db_path) as conn:
            evaluated_at = datetime.now(timezone.utc).isoformat()
            for archive_id, (_, (home_score, away_score)) in mapped.items():
                cursor = conn.execute("""
                    UPDATE prediction_history
                    SET actual_outcome=?, actual_home_score=?, actual_away_score=?,
                        actual_over_1_5=?, actual_over_2_5=?, actual_over_3_5=?,
                        actual_btts_yes=?, evaluated_at_utc=?
                    WHERE match_id=? AND actual_outcome IS NULL
                """, (_outcome(home_score, away_score), home_score, away_score,
                      int(home_score + away_score >= 2),
                      int(home_score + away_score >= 3),
                      int(home_score + away_score >= 4),
                      int(home_score > 0 and away_score > 0),
                      evaluated_at, archive_id))
                updated += cursor.rowcount
            conn.commit()

    result = {
        "confirmed_link_fixture_metadata": dict(confirmed_link_metadata),
        "prediction_match_diagnostics": dict(sorted(prediction_diagnostics.items())),
        "mode": "APPLY" if apply else "DRY_RUN",
        "pending_prediction_match_ids": len(prediction_fixtures),
        "unique_canonical_matches_with_confirmed_scores": len(scores),
        "confirmed_links_matched_by_id": direct_id_links,
        "confirmed_links_bridged_by_unique_fixture": fixture_bridge_links,
        "confirmed_links_ambiguous_fixture": ambiguous_confirmed_links,
        "confirmed_links_without_fixture_match": unmatched_confirmed_links,
        "canonical_matches_with_conflicting_confirmed_scores": conflicting_canonical_scores,
        "uniquely_mapped_prediction_match_ids": len(mapped),
        "direct_fixture_prediction_match_ids": direct_fixture_mapped,
        "direct_fixture_score_conflicts": direct_fixture_conflicts,
        "rows_would_be_or_were_evaluated": updated if apply else sum(
            pending_rows_by_id.get(archive_id, 0) for archive_id in mapped
        ),
        "ambiguous_prediction_match_ids": ambiguous,
        "no_unique_canonical_candidate": no_candidate,
        "no_confirmed_score_for_unique_match": no_confirmed_score,
        "policy": "UNIQUE_ORDERED_OR_REVERSED_TEAMS_AND_KICKOFF_6H; SCORE_ORIENTATION_NORMALIZED; CONFIRMED_UNCONFLICTED_SCORE_ONLY; NEVER_OVERWRITE",
    }
    print("PREDICTION_RECONCILIATION_SUMMARY", result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    reconcile(apply=args.apply)


if __name__ == "__main__":
    main()
