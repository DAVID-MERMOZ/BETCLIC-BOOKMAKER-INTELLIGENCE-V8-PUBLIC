"""Backfill pre-match predictions from retained GitHub Actions artifacts.

Dry-run by default. Use --apply only inside the protected private-data runner.
"""
import argparse
import hashlib
import csv
import math
import os
import sqlite3
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from prediction_history import persist_predictions
from match_results_report import (
    split_teams, similarity, squad_compatible, parse_date,
    MAX_DATE_DELTA_HOURS,
)

PUBLIC_REPO = "DAVID-MERMOZ/BETCLIC-BOOKMAKER-INTELLIGENCE-V8-PUBLIC"
PRIVATE_REPO = "DAVID-MERMOZ/BETCLIC-BOOKMAKER-INTELLIGENCE-V8"
MAIN_WORKFLOW = ".github/workflows/main.yml"
PILOT_WORKFLOW = ".github/workflows/pilot-validation.yml"
DB_PATH = Path("data/betclic_history.db")
MAX_RUNS_PER_EXECUTION = 12
ARTIFACT_DOWNLOAD_TIMEOUT_SECONDS = 45
REQUIRED = ("match_id", "match_name", "kickoff_utc", "prediction",
            "prob_home", "prob_draw", "prob_away", "model_status")


def parse_utc(value):
    if not value:
        raise ValueError("timestamp missing")
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("timestamp has no timezone")
    return parsed.astimezone(timezone.utc)


def effective_generated_at(row, artifact_created_at):
    """Prefer the exact row timestamp; use artifact upload time for legacy CSVs."""
    return row.get("generated_at_utc") or artifact_created_at


def admissible_row(row, generated_at):
    if any(not row.get(key) for key in REQUIRED):
        return False
    if row["prediction"] not in {"HOME", "DRAW", "AWAY", "1", "N", "2"}:
        return False
    try:
        kickoff = parse_utc(row["kickoff_utc"])
        if parse_utc(generated_at) >= kickoff:
            return False
        probs = [float(row[k]) for k in ("prob_home", "prob_draw", "prob_away")]
        if not all(math.isfinite(p) and 0.0 <= p <= 1.0 for p in probs):
            return False
        if abs(sum(probs) - 1.0) > 0.02:
            return False
    except (TypeError, ValueError, OverflowError):
        return False
    return True


def github_cli_env():
    env = os.environ.copy()
    # The private token is required to read retained artifacts from the vault.
    token = env.get("PRIVATE_REPO_TOKEN") or env.get("GH_TOKEN") or env.get("GITHUB_TOKEN")
    if token:
        env["GH_TOKEN"] = token
    return env


def gh(*args):
    result = subprocess.run(["gh", *args], check=True, text=True,
                            capture_output=True, env=github_cli_env(), timeout=45)
    return result.stdout


def list_runs(repo=PUBLIC_REPO, workflow_path=MAIN_WORKFLOW):
    output = gh("api", "--paginate", "--jq",
                '.workflow_runs[] | select(.path == "' + workflow_path +
                '" and .conclusion == "success") | [.id, .created_at] | @tsv',
                f"repos/{repo}/actions/runs?per_page=100")
    runs = []
    for line in output.splitlines():
        parts = line.split("\t")
        if len(parts) == 2:
            runs.append((parts[0], parts[1]))
    return runs


def checkpoint_run_key(repo, run_id):
    # Preserve legacy public checkpoint keys; namespace private checkpoints.
    return str(run_id) if repo == PUBLIC_REPO else f"{repo}::{run_id}"


def checkpoint_artifact_key(repo, artifact_id):
    return str(artifact_id) if repo == PUBLIC_REPO else f"{repo}::{artifact_id}"


def list_run_sources():
    sources = [
        (repo, run_id, created_at)
        for repo in (PUBLIC_REPO, PRIVATE_REPO)
        for workflow_path in (MAIN_WORKFLOW, PILOT_WORKFLOW)
        for run_id, created_at in list_runs(repo, workflow_path)
    ]
    return sorted(sources, key=lambda item: item[2], reverse=True)


def select_run_batch(runs, limit=MAX_RUNS_PER_EXECUTION):
    """Process only the newest bounded set; artifact checkpoints resume the rest."""
    if limit < 1:
        raise ValueError("limit must be positive")
    return list(runs)[:limit]


def artifact_names(run_id, repo=PUBLIC_REPO):
    # Artifact upload time is a conservative upper bound for when its CSV existed.
    # Run creation can precede prediction generation and admit post-kickoff rows.
    output = gh("api", "--jq",
                '.artifacts[] | select(.expired == false) | [.id, .name, .created_at] | @tsv',
                f"repos/{repo}/actions/runs/{run_id}/artifacts")
    artifacts = []
    for line in output.splitlines():
        parts = line.split("\t")
        if len(parts) == 3 and all(part.strip() for part in parts):
            artifacts.append((str(parts[0]).strip(), parts[1].strip(), parts[2].strip()))
    return artifacts


def ensure_backfill_checkpoint(db_path=DB_PATH):
    """Create a durable private checkpoint so completed artifacts are not redownloaded."""
    with sqlite3.connect(db_path) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS prediction_backfill_artifacts (
                artifact_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                artifact_name TEXT NOT NULL,
                artifact_created_at_utc TEXT NOT NULL,
                processed_at_utc TEXT NOT NULL,
                eligible_rows INTEGER NOT NULL DEFAULT 0,
                inserted_rows INTEGER NOT NULL DEFAULT 0
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS prediction_backfill_scanned_runs (
                run_id TEXT PRIMARY KEY,
                scanned_at_utc TEXT NOT NULL,
                artifact_count INTEGER NOT NULL DEFAULT 0
            )
        """)
        conn.commit()


def load_processed_artifact_ids(db_path=DB_PATH):
    ensure_backfill_checkpoint(db_path)
    with sqlite3.connect(db_path) as conn:
        return {str(row[0]) for row in conn.execute(
            "SELECT artifact_id FROM prediction_backfill_artifacts"
        )}


def load_scanned_run_ids(db_path=DB_PATH):
    ensure_backfill_checkpoint(db_path)
    with sqlite3.connect(db_path) as conn:
        return {str(row[0]) for row in conn.execute(
            "SELECT run_id FROM prediction_backfill_scanned_runs"
        )}


def mark_run_scanned(run_id, artifact_count, db_path=DB_PATH):
    ensure_backfill_checkpoint(db_path)
    with sqlite3.connect(db_path) as conn:
        conn.execute("""
            INSERT OR IGNORE INTO prediction_backfill_scanned_runs (
                run_id, scanned_at_utc, artifact_count
            ) VALUES (?, ?, ?)
        """, (str(run_id), datetime.now(timezone.utc).isoformat(),
              int(artifact_count)))
        conn.commit()


def select_run_batch(runs, seen_run_ids, limit=MAX_RUNS_PER_EXECUTION):
    """Select newest unscanned runs; accepts legacy (id,date) and (repo,id,date)."""
    if limit < 1:
        raise ValueError("limit must be positive")
    seen = {str(value) for value in seen_run_ids}
    selected = []
    for run in runs:
        if len(run) == 2:
            run_id, _created_at = run
            key = str(run_id)
        elif len(run) == 3:
            repo, run_id, _created_at = run
            key = checkpoint_run_key(repo, run_id)
        else:
            raise ValueError("run tuple must contain (id,date) or (repo,id,date)")
        if key not in seen:
            selected.append(run)
        if len(selected) >= limit:
            break
    return selected


def mark_artifact_processed(artifact_id, run_id, artifact_name, created_at,
                            eligible_rows, inserted_rows, db_path=DB_PATH):
    ensure_backfill_checkpoint(db_path)
    with sqlite3.connect(db_path) as conn:
        conn.execute("""
            INSERT OR IGNORE INTO prediction_backfill_artifacts (
                artifact_id, run_id, artifact_name, artifact_created_at_utc,
                processed_at_utc, eligible_rows, inserted_rows
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (str(artifact_id), str(run_id), str(artifact_name), str(created_at),
              datetime.now(timezone.utc).isoformat(), int(eligible_rows), int(inserted_rows)))
        conn.commit()


def process_artifact(run_id, generated_at, artifact, temp_root, apply, seen_keys,
                     fixtures=None, repo=PUBLIC_REPO):
    target = temp_root / f"run-{repo.split('/')[-1]}-{run_id}-{len(list(temp_root.iterdir()))}"
    target.mkdir(parents=True, exist_ok=True)
    subprocess.run(["gh", "run", "download", str(run_id), "--repo", repo,
                    "--name", artifact, "--dir", str(target)],
                   check=True, text=True, capture_output=True,
                   timeout=ARTIFACT_DOWNLOAD_TIMEOUT_SECONDS,
                   env=github_cli_env())
    csv_files = list(target.rglob("team_form_predictions.csv"))
    if not csv_files:
        return {"run_id": run_id, "artifact": artifact, "csv": False,
                "rows": 0, "inserted": 0}
    inserted = 0
    valid_count = 0
    for csv_path in csv_files:
        with csv_path.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames or not set(REQUIRED).issubset(reader.fieldnames):
                continue
            rows_by_timestamp = {}
            for row in reader:
                row_timestamp = effective_generated_at(row, generated_at)
                if not admissible_row(row, row_timestamp):
                    continue
                normalized_timestamp = parse_utc(row_timestamp).isoformat()
                if fixtures is not None:
                    fixture = (str(row["match_name"]).strip(), str(row["kickoff_utc"]).strip())
                    fixtures.setdefault(str(row["match_id"]), set()).add(fixture)
                key = (str(run_id), str(row["match_id"]))
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                rows_by_timestamp.setdefault(normalized_timestamp, []).append(row)
            valid_count += sum(len(rows) for rows in rows_by_timestamp.values())
            if apply:
                for group_index, (snapshot_time, rows) in enumerate(sorted(rows_by_timestamp.items())):
                    if not rows:
                        continue
                    staged = target / f"validated-{csv_path.stem}-{group_index}.csv"
                    with staged.open("w", newline="", encoding="utf-8") as out:
                        writer = csv.DictWriter(out, fieldnames=reader.fieldnames)
                        writer.writeheader()
                        writer.writerows(rows)
                    result = persist_predictions(
                        db_path=DB_PATH, csv_path=staged, run_id=run_id,
                        generated_at=snapshot_time)
                    inserted += result.get("inserted", 0)
    return {"repository": repo, "run_id": str(run_id), "artifact": artifact, "csv": True,
            "rows": valid_count, "inserted": inserted}


def _id_fingerprint(value):
    """Return a short, non-reversible diagnostic token for an identifier."""
    return hashlib.sha256(str(value).encode("utf-8")).hexdigest()[:10]


def audit_existing_database(candidate_keys):
    """Compare unique candidates with the restored DB without modifying it."""
    uri = f"file:{DB_PATH.resolve().as_posix()}?mode=ro"
    with sqlite3.connect(uri, uri=True) as conn:
        existing_keys = {
            (str(run_id), str(match_id))
            for run_id, match_id in conn.execute(
                "SELECT workflow_run_id, match_id FROM prediction_history"
            )
        }
        evaluated_ids = {
            str(row[0]) for row in conn.execute(
                "SELECT DISTINCT match_id FROM prediction_history "
                "WHERE actual_outcome IS NOT NULL"
            )
        }
        confirmed_rows = conn.execute("""
            SELECT betclic_match_id,
                   COUNT(DISTINCT CAST(home_score AS TEXT) || ':' ||
                                  CAST(away_score AS TEXT))
            FROM validated_match_links
            WHERE validation_status='CONFIRMED'
              AND home_score IS NOT NULL AND away_score IS NOT NULL
            GROUP BY betclic_match_id
        """).fetchall()
        unambiguous_confirmed_ids = {
            str(match_id) for match_id, variants in confirmed_rows if variants == 1
        }

    candidate_ids = {str(match_id) for _, match_id in candidate_keys}
    # Compare both raw IDs and whitespace-trimmed IDs. This is diagnostic only:
    # no fuzzy/team-name matching and no result link is created automatically.
    normalized_candidate_ids = {value.strip() for value in candidate_ids}
    normalized_evaluated_ids = {value.strip() for value in evaluated_ids}
    normalized_confirmed_ids = {value.strip() for value in unambiguous_confirmed_ids}
    existing_candidate_keys = candidate_keys & existing_keys
    exact_confirmed_overlap = candidate_ids & unambiguous_confirmed_ids
    trimmed_confirmed_overlap = normalized_candidate_ids & normalized_confirmed_ids
    exact_evaluated_overlap = candidate_ids & evaluated_ids
    trimmed_evaluated_overlap = normalized_candidate_ids & normalized_evaluated_ids
    return {
        "unique_candidate_keys": len(candidate_keys),
        "unique_candidate_match_ids": len(candidate_ids),
        "already_in_database_keys": len(existing_candidate_keys),
        "new_candidate_keys": len(candidate_keys - existing_keys),
        "candidate_matches_with_evaluated_prediction": len(exact_evaluated_overlap),
        "candidate_matches_with_unambiguous_confirmed_score": len(exact_confirmed_overlap),
        "trimmed_id_overlap_with_evaluated_prediction": len(trimmed_evaluated_overlap),
        "trimmed_id_overlap_with_confirmed_score": len(trimmed_confirmed_overlap),
        "candidate_id_fingerprints_sample": sorted(_id_fingerprint(value) for value in candidate_ids)[:25],
        "confirmed_betclic_id_fingerprints_sample": sorted(_id_fingerprint(value) for value in unambiguous_confirmed_ids)[:25],
        "evaluated_prediction_id_fingerprints_sample": sorted(_id_fingerprint(value) for value in evaluated_ids)[:25],
        "confirmed_links_total": len(unambiguous_confirmed_ids),
        "evaluated_match_ids_total": len(evaluated_ids),
        "diagnostic_note": "ID-only comparison; samples are SHA-256 fingerprints, not raw IDs; never auto-link."
    }



def audit_name_date_crosswalk(fixtures):
    """Read-only, aggregate-only crosswalk; never creates or persists links.

    Unique candidates require ordered home/away names, compatible squad
    markers, both team similarities >= 0.95, and kickoff within 12 hours.
    Conflicting archive records and multiple canonical candidates are
    ambiguous. No identifiers or team names are returned.
    """
    if not fixtures:
        return {
            "fixtures_examined": 0, "unique_crosswalk_candidates": 0,
            "ambiguous_crosswalk_candidates": 0, "no_crosswalk_candidate": 0,
            "conflicting_archive_fixtures": 0,
            "crosswalk_policy": "READ_ONLY_AGGREGATE_ONLY_NO_LINKS",
        }
    uri = f"file:{DB_PATH.resolve().as_posix()}?mode=ro"
    with sqlite3.connect(uri, uri=True) as conn:
        rows = conn.execute(
            "SELECT match_name, match_date FROM matches WHERE lower(sport)='football'"
        ).fetchall()

    canonical = []
    for name, kickoff in rows:
        home, away = split_teams(name)
        dt = parse_date(kickoff)
        if home and away and dt:
            canonical.append((home, away, dt))

    unique = ambiguous = none = conflicts = 0
    for variants in fixtures.values():
        if len(variants) != 1:
            conflicts += 1
            ambiguous += 1
            continue
        name, kickoff = next(iter(variants))
        home, away = split_teams(name)
        dt = parse_date(kickoff)
        if not home or not away or not dt:
            none += 1
            continue
        candidates = 0
        for canonical_home, canonical_away, canonical_dt in canonical:
            delta = abs((dt - canonical_dt).total_seconds()) / 3600
            if delta > MAX_DATE_DELTA_HOURS:
                continue
            if not squad_compatible(home, canonical_home):
                continue
            if not squad_compatible(away, canonical_away):
                continue
            if similarity(home, canonical_home) < 0.95:
                continue
            if similarity(away, canonical_away) < 0.95:
                continue
            candidates += 1
        if candidates == 1:
            unique += 1
        elif candidates > 1:
            ambiguous += 1
        else:
            none += 1

    return {
        "fixtures_examined": len(fixtures),
        "unique_crosswalk_candidates": unique,
        "ambiguous_crosswalk_candidates": ambiguous,
        "no_crosswalk_candidate": none,
        "conflicting_archive_fixtures": conflicts,
        "crosswalk_policy": "READ_ONLY_AGGREGATE_ONLY_NO_LINKS",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true",
                        help="write validated rows into the private SQLite database")
    args = parser.parse_args()
    if args.apply and os.getenv("BETCLIC_BACKFILL_APPROVED") != "YES":
        raise SystemExit("--apply requires BETCLIC_BACKFILL_APPROVED=YES")
    public_main_runs = list_runs(PUBLIC_REPO, MAIN_WORKFLOW)
    private_main_runs = list_runs(PRIVATE_REPO, MAIN_WORKFLOW)
    public_pilot_runs = list_runs(PUBLIC_REPO, PILOT_WORKFLOW)
    private_pilot_runs = list_runs(PRIVATE_REPO, PILOT_WORKFLOW)
    runs = [
        (repo, run_id, created_at)
        for repo, source_runs in (
            (PUBLIC_REPO, public_main_runs),
            (PRIVATE_REPO, private_main_runs),
            (PUBLIC_REPO, public_pilot_runs),
            (PRIVATE_REPO, private_pilot_runs),
        )
        for run_id, created_at in source_runs
    ]
    runs.sort(key=lambda item: item[2], reverse=True)
    scanned = artifacts_seen = rows = inserted = skipped_checkpoint = 0
    run_scan_errors = artifact_download_errors = runs_checkpointed = 0
    details = []
    ensure_backfill_checkpoint()
    processed_artifacts = load_processed_artifact_ids()
    scanned_runs = load_scanned_run_ids()
    selected_runs = select_run_batch(runs, scanned_runs)
    seen_keys = set()
    archived_fixtures = {}
    with tempfile.TemporaryDirectory(prefix="betclic-backfill-") as tmp:
        root = Path(tmp)
        for repo, run_id, _run_created_at in selected_runs:
            scanned += 1
            run_key = checkpoint_run_key(repo, run_id)
            try:
                artifacts = artifact_names(run_id, repo)
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
                run_scan_errors += 1
                print("BACKFILL_RUN_SCAN_ERROR", {
                    "repository": repo,
                    "run_id": str(run_id),
                    "returncode": getattr(exc, "returncode", None),
                    "timed_out": isinstance(exc, subprocess.TimeoutExpired),
                }, flush=True)
                continue

            run_ok = True
            for artifact_id, name, artifact_created_at in artifacts:
                artifact_key = checkpoint_artifact_key(repo, artifact_id)
                if artifact_key in processed_artifacts:
                    skipped_checkpoint += 1
                    continue
                artifacts_seen += 1
                try:
                    result = process_artifact(
                        run_id, artifact_created_at, name, root, args.apply,
                        seen_keys, archived_fixtures, repo=repo)
                    rows += result["rows"]
                    inserted += result["inserted"]
                    mark_artifact_processed(
                        artifact_key, run_key, name, artifact_created_at,
                        result["rows"], result["inserted"])
                    processed_artifacts.add(artifact_key)
                    if result["csv"] and result["rows"]:
                        details.append(result)
                except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
                    run_ok = False
                    artifact_download_errors += 1
                    reason = "download_timeout" if isinstance(exc, subprocess.TimeoutExpired) else "download_or_api_error"
                    print(f"ARTIFACT_SKIP repo={repo} run={run_id} artifact={artifact_id} reason={reason}")
            if run_ok:
                mark_run_scanned(run_key, len(artifacts))
                scanned_runs.add(run_key)
                runs_checkpointed += 1

    audit = audit_existing_database(seen_keys)
    print("BACKFILL_DATABASE_AUDIT", audit)
    print("BACKFILL_NAME_DATE_CROSSWALK", audit_name_date_crosswalk(archived_fixtures))
    print("BACKFILL_SUMMARY", {
        "mode": "APPLY" if args.apply else "DRY_RUN",
        "available_public_main_runs": len(public_main_runs),
        "available_private_main_runs": len(private_main_runs),
        "available_public_pilot_runs": len(public_pilot_runs),
        "available_private_pilot_runs": len(private_pilot_runs),
        "available_prediction_workflow_runs_total": len(runs),
        "previously_scanned_runs": len(scanned_runs) - sum(
            1 for repo, run_id, _ in selected_runs
            if checkpoint_run_key(repo, run_id) in scanned_runs
        ),
        "selected_runs": len(selected_runs),
        "max_runs_per_execution": MAX_RUNS_PER_EXECUTION,
        "successful_runs_checkpointed": runs_checkpointed,
        "run_scan_errors": run_scan_errors,
        "artifact_download_errors": artifact_download_errors,
        "unexpired_artifacts_scanned": artifacts_seen,
        "artifacts_skipped_from_processed_checkpoint": skipped_checkpoint,
        "artifacts_skipped_from_private_checkpoint": skipped_checkpoint,
        "eligible_pre_match_rows": rows,
        "inserted_rows": inserted,
        "artifacts_with_eligible_rows": len(details),
    })
    for item in details:
        print("BACKFILL_ARTIFACT", item)


if __name__ == "__main__":
    main()
