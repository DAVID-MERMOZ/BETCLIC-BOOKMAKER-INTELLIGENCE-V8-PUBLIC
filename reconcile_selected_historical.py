"""Targeted, fail-closed reconciliation for the ten reviewed audit candidates.

The allowlist is deliberately fixed. Provider evidence is from football-data.org;
this script does not claim independent multi-provider confirmation.
Dry-run is the default. Apply requires BETCLIC_SELECTED_RECONCILIATION_APPROVED=YES.
All five fixtures are validated before a single row is changed, in one transaction.
"""
import argparse
import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from match_results_report import split_teams, norm, squad_compatible, parse_date

DB_PATH = Path("data/betclic_history.db")
ALLOWLIST = {
    "1268170347270146": {"provider_id": "560649", "home": "Brentford", "away": "Everton", "date": "2026-11-23T20:00:00Z", "score": (4, 0)},
    "1271904160731136": {"provider_id": "575396", "home": "Bodø/Glimt", "away": "LASK Linz", "date": "2026-11-24T17:45:00Z", "score": (1, 0)},
    "1271904177508352": {"provider_id": "575398", "home": "Manchester City", "away": "Naples", "date": "2026-11-24T20:00:00Z", "score": (2, 2)},
    "1271904506773504": {"provider_id": "575400", "home": "Feyenoord", "away": "FC Porto", "date": "2026-11-24T20:00:00Z", "score": (0, 1)},
    "1271905024757778": {"provider_id": "575399", "home": "Arsenal", "away": "Borussia Dortmund", "date": "2026-11-24T20:00:00Z", "score": (1, 1)},
    "1271904379887616": {"provider_id": "575395", "home": "Galatasaray", "away": "Aston Villa", "date": "2026-11-24T17:45:00Z", "score": (1, 0)},
    "1271902414852096": {"provider_id": "575401", "home": "Slovan Bratislava", "away": "Betis", "date": "2026-11-24T20:00:00Z", "score": (0, 2)},
    "1271904014995456": {"provider_id": "575402", "home": "RB Leipzig", "away": "RC Lens", "date": "2026-11-24T20:00:00Z", "score": (3, 1)},
    "1271904806666240": {"provider_id": "575407", "home": "Atlético Madrid", "away": "Viking FK", "date": "2026-11-25T20:00:00Z", "score": (2, 0)},
    "1271932149338112": {"provider_id": "575412", "home": "Shakhtar Donetsk", "away": "Fenerbahçe", "date": "2026-11-25T20:00:00Z", "score": (0, 1)},
}
SOURCE = "football-data.org"

def outcome(home, away):
    return "HOME" if home > away else "AWAY" if home < away else "DRAW"

def _same_fixture(name, expected):
    """Compare ordered teams using the audit's conservative canonical normalizer.

    This removes club suffixes such as FC/CF and applies only the exact aliases
    already used by the read-only candidate audit. Squad markers remain guarded.
    """
    h, a = split_teams(name or "")
    if not h or not a:
        return False
    return (
        squad_compatible(h, expected["home"])
        and squad_compatible(a, expected["away"])
        and norm(h) == norm(expected["home"])
        and norm(a) == norm(expected["away"])
    )

def reconcile_selected(db_path=DB_PATH, apply=False):
    if apply and os.getenv("BETCLIC_SELECTED_RECONCILIATION_APPROVED") != "YES":
        raise SystemExit("Apply requires BETCLIC_SELECTED_RECONCILIATION_APPROVED=YES")
    uri = f"file:{Path(db_path).resolve().as_posix()}?mode=ro"
    with sqlite3.connect(uri, uri=True) as conn:
        conn.row_factory = sqlite3.Row
        tables = {r["name"] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        required_tables = {"prediction_history", "matches", "provider_results"}
        if not required_tables.issubset(tables):
            raise RuntimeError(f"Missing tables: {sorted(required_tables - tables)}")
        pred_cols = {r["name"] for r in conn.execute("PRAGMA table_info(prediction_history)")}
        required_cols = {"match_id","match_name","kickoff_utc","actual_outcome","actual_home_score","actual_away_score","actual_over_1_5","actual_over_2_5","actual_over_3_5","actual_btts_yes","evaluated_at_utc"}
        if not required_cols.issubset(pred_cols):
            raise RuntimeError(f"Missing prediction columns: {sorted(required_cols - pred_cols)}")
        provider_cols = {r["name"] for r in conn.execute("PRAGMA table_info(provider_results)")}
        needed_provider = {"provider","provider_match_id","utc_date","home_team","away_team","home_score","away_score","status"}
        if not needed_provider.issubset(provider_cols):
            raise RuntimeError(f"Missing provider columns: {sorted(needed_provider - provider_cols)}")
        plans = []
        for archive_id, expected in ALLOWLIST.items():
            rows = conn.execute("""SELECT match_id, match_name, kickoff_utc, actual_outcome
                FROM prediction_history WHERE CAST(match_id AS TEXT)=?""", (archive_id,)).fetchall()
            if not rows:
                raise RuntimeError(f"{archive_id}: no archived prediction rows")
            fixtures = {(r["match_name"], r["kickoff_utc"]) for r in rows}
            if len(fixtures) != 1:
                raise RuntimeError(f"{archive_id}: inconsistent archived fixture metadata")
            match_name, kickoff_raw = next(iter(fixtures))
            if not _same_fixture(match_name, expected):
                raise RuntimeError(f"{archive_id}: archived team names do not exactly match allowlist")
            kickoff = parse_date(kickoff_raw)
            expected_date = parse_date(expected["date"])
            if not kickoff or not expected_date or abs((kickoff-expected_date).total_seconds()) > 60:
                raise RuntimeError(f"{archive_id}: archived kickoff mismatch")
            provider_rows = conn.execute("""SELECT provider, provider_match_id, utc_date,
                home_team, away_team, home_score, away_score, status
                FROM provider_results WHERE provider=? AND CAST(provider_match_id AS TEXT)=?""",
                (SOURCE, expected["provider_id"])).fetchall()
            if len(provider_rows) != 1:
                raise RuntimeError(f"{archive_id}: expected exactly one provider result, found {len(provider_rows)}")
            pr = provider_rows[0]
            if (str(pr["status"]).upper() != "FINISHED" or pr["home_score"] is None or pr["away_score"] is None):
                raise RuntimeError(f"{archive_id}: provider result is not a completed scored fixture")
            if not _same_fixture(f'{pr["home_team"]} - {pr["away_team"]}', expected):
                raise RuntimeError(f"{archive_id}: provider teams mismatch; provider={pr['home_team']} - {pr['away_team']}; expected={expected['home']} - {expected['away']}")
            provider_date = parse_date(pr["utc_date"])
            if not provider_date or abs((provider_date-expected_date).total_seconds()) > 60:
                raise RuntimeError(f"{archive_id}: provider kickoff mismatch")
            score = (int(pr["home_score"]), int(pr["away_score"]))
            if score != tuple(expected["score"]):
                raise RuntimeError(f"{archive_id}: provider score differs from audited candidate")
            # Require one unique canonical fixture with exact ordered teams and kickoff.
            canonical = conn.execute("""SELECT match_id, match_name, match_date FROM matches
                WHERE lower(sport)='football'""").fetchall()
            hits = []
            for cr in canonical:
                if not _same_fixture(cr["match_name"], expected):
                    continue
                cdate = parse_date(cr["match_date"])
                if cdate and abs((cdate-expected_date).total_seconds()) <= 6*3600:
                    hits.append(cr["match_id"])
            if len(set(map(str, hits))) != 1:
                raise RuntimeError(f"{archive_id}: canonical fixture is not unique ({len(set(map(str,hits)))})")
            evaluated = [r["actual_outcome"] for r in rows if r["actual_outcome"] is not None]
            expected_outcome = outcome(*score)
            if evaluated and any(v != expected_outcome for v in evaluated):
                raise RuntimeError(f"{archive_id}: existing evaluated prediction conflicts with provider outcome")
            plans.append({"archive_match_id":archive_id,"prediction_rows":len(rows),
                "pending_rows":sum(r["actual_outcome"] is None for r in rows),
                "canonical_match_id":str(hits[0]),"provider":SOURCE,
                "provider_match_id":expected["provider_id"],"score":f"{score[0]}-{score[1]}",
                "outcome":expected_outcome})
    # All five checks have passed. Re-open writable DB only after validation.
    updated = 0
    if apply:
        with sqlite3.connect(db_path) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                for plan in plans:
                    hs, aw = map(int, plan["score"].split("-"))
                    cur = conn.execute("""UPDATE prediction_history SET actual_outcome=?,
                        actual_home_score=?, actual_away_score=?, actual_over_1_5=?,
                        actual_over_2_5=?, actual_over_3_5=?, actual_btts_yes=?,
                        evaluated_at_utc=? WHERE CAST(match_id AS TEXT)=? AND actual_outcome IS NULL""",
                        (plan["outcome"],hs,aw,int(hs+aw>=2),int(hs+aw>=3),
                         int(hs+aw>=4),int(hs>0 and aw>0),
                         datetime.now(timezone.utc).isoformat(),plan["archive_match_id"]))
                    updated += cur.rowcount
                conn.commit()
            except Exception:
                conn.rollback()
                raise
    result = {"mode":"APPLY" if apply else "DRY_RUN","source_limit":"single provider (football-data.org); not independent multi-source confirmation",
        "allowlisted_matches":len(plans),"prediction_rows_total":sum(p["prediction_rows"] for p in plans),
        "pending_prediction_rows":sum(p["pending_rows"] for p in plans),
        "rows_updated":updated,"matches":plans,
        "database_write_operations":1 if apply and updated else 0}
    print("SELECTED_HISTORICAL_RECONCILIATION",json.dumps(result,ensure_ascii=False))
    return result

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--apply",action="store_true")
    args=parser.parse_args()
    reconcile_selected(apply=args.apply)

if __name__=="__main__":
    main()
