"""Actualisation cible du volet marche pour les matchs signales.

Lecture seule de SQLite. Le modele de forme n'est pas re-entraine ici :
les probabilites du modele existantes sont conservees et explicitement marquees
comme non recalculees. Seules les probabilites de marche sont actualisees.
"""
from __future__ import annotations

import argparse
import csv
import sqlite3
import unicodedata
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from baseline_market_evaluation import MARKET, validate_probability_map
from daily_fixture_sample import market_anchored_probabilities
from market_divergence_learning import apply_market_calibrator, load_validated_market_calibrator
from team_form_model_experiment import market_comparison_status, prediction_action_status

DB_PATH = Path("data/betclic_history.db")
CHANGES_PATH = Path("reports/changes_to_refresh.csv")
PREDICTIONS_PATH = Path("reports/team_form_predictions.csv")
DAILY_PREDICTIONS_PATH = Path("reports/todays_sample_predictions.csv")
OUTPUT_PATH = Path("reports/targeted_market_refresh.csv")
CLASSES = ("HOME", "DRAW", "AWAY")
# Keep the targeted report aligned with the daily prediction sample freshness rule.
MAX_MARKET_SNAPSHOT_AGE_MINUTES = 120
FIELDS = [
    "match_id", "match_name", "kickoff_utc", "refresh_checked_at_utc",
    "market_name", "market_status", "market_snapshot_utc", "market_prob_home",
    "market_prob_draw", "market_prob_away", "model_status",
    "model_probabilities_status", "targeted_refresh_status",
    "reason",
]


def norm(value: str) -> str:
    value = unicodedata.normalize("NFKD", str(value or ""))
    value = "".join(c for c in value if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()


def split_teams(name: str):
    for sep in (" - ", " – ", " — ", " vs ", " v "):
        parts = str(name or "").split(sep)
        if len(parts) == 2 and norm(parts[0]) and norm(parts[1]):
            return norm(parts[0]), norm(parts[1])
    return None, None


def outcome_for_selection(selection, home, away):
    label = norm(selection)
    if label in {"x", "n", "d", "draw", "tie", "nul", "match nul", "egalite", "empate"}:
        return "DRAW"
    if label in {"1", "home", "home win", "domicile", "victoire domicile"} or label == home:
        return "HOME"
    if label in {"2", "away", "away win", "exterieur", "victoire exterieur"} or label == away:
        return "AWAY"
    return None


def parse_utc(value):
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)
    except (TypeError, ValueError):
        return None


def latest_market_snapshot(rows, match_name, kickoff, now, not_before=None):
    home, away = split_teams(match_name)
    if not home or not away:
        return None
    kickoff_dt = parse_utc(kickoff)
    now_dt = now.astimezone(timezone.utc)
    if kickoff_dt is None or kickoff_dt <= now_dt:
        return None
    snapshots = defaultdict(dict)
    for selection, odds, suspended, stamp in rows:
        stamp_dt = parse_utc(stamp)
        if stamp_dt is None or stamp_dt > kickoff_dt or stamp_dt > now_dt:
            continue
        # Ne jamais presenter un ancien snapshot comme une actualisation du changement.
        if not_before is not None and stamp_dt < not_before:
            continue
        if suspended:
            continue
        try:
            odds = float(odds)
        except (TypeError, ValueError):
            continue
        if odds <= 1:
            continue
        outcome = outcome_for_selection(selection, home, away)
        if outcome:
            snapshots[stamp][outcome] = odds
    complete = []
    for stamp, prices in snapshots.items():
        if set(prices) != set(CLASSES):
            continue
        implied = {key: 1.0 / prices[key] for key in CLASSES}
        total = sum(implied.values())
        if total > 0:
            complete.append((stamp, {key: implied[key] / total for key in CLASSES}))
    return max(complete, key=lambda item: item[0]) if complete else None


def build_targeted_refresh(db_path, changes_path, predictions_path, now=None):
    now = now or datetime.now(timezone.utc)
    checked_at = now.astimezone(timezone.utc).isoformat()
    with changes_path.open(encoding="utf-8", newline="") as handle:
        change_rows = list(csv.DictReader(handle))
    affected = set()
    changed_markets = defaultdict(set)
    changed_after = {}
    for row in change_rows:
        match_id = str(row.get("match_id") or "")
        market_name = str(row.get("market_name") or "")
        # This module refreshes only the 1X2 market; unrelated odds changes
        # must not invalidate the daily 1X2 consensus.
        if not match_id or norm(market_name) != norm(MARKET):
            continue
        affected.add(match_id)
        key = (match_id, market_name)
        changed_markets[match_id].add(market_name)
        changed_at = parse_utc(row.get("latest_snapshot_at"))
        if changed_at is not None and (key not in changed_after or changed_at > changed_after[key]):
            changed_after[key] = changed_at
    with predictions_path.open(encoding="utf-8", newline="") as handle:
        prediction_rows = {str(row["match_id"]): row for row in csv.DictReader(handle)}

    if not affected:
        return []
    uri = Path(db_path).resolve().as_uri() + "?mode=ro"
    with sqlite3.connect(uri, uri=True) as conn:
        matches = conn.execute(
            f"SELECT match_id, match_name, match_date FROM matches WHERE match_id IN ({','.join('?' for _ in affected)})",
            tuple(sorted(affected)),
        ).fetchall()
        rows_by_id = defaultdict(list)
        for match_id, name, kickoff in matches:
            live_row = conn.execute(
                "SELECT COALESCE(is_live, 0) FROM matches WHERE match_id=?",
                (str(match_id),),
            ).fetchone()
            market_rows = {}
            for market_name in sorted(changed_markets.get(str(match_id), set())):
                odds_rows = conn.execute(
                    """SELECT selection_name, odds, suspended, collected_at
                       FROM odds_history
                       WHERE match_id=? AND market_name=?
                       ORDER BY collected_at""",
                    (str(match_id), market_name),
                ).fetchall()
                market_rows[market_name] = odds_rows
            rows_by_id[str(match_id)] = (name, kickoff, market_rows, bool(live_row and live_row[0]))

    output = []
    for match_id in sorted(affected):
        prior = prediction_rows.get(match_id, {})
        match_data = rows_by_id.get(match_id)
        if not match_data:
            output.append({
                "match_id": match_id, "match_name": prior.get("match_name", ""),
                "kickoff_utc": prior.get("kickoff_utc", ""),
                "refresh_checked_at_utc": checked_at,
                "market_name": "", "market_status": "MATCH_NOT_FOUND_IN_DB", "market_snapshot_utc": "",
                "market_prob_home": "", "market_prob_draw": "", "market_prob_away": "",
                "model_status": prior.get("model_status", "UNKNOWN"),
                "model_probabilities_status": "UNCHANGED_NOT_RECALCULATED",
                "targeted_refresh_status": "INCOMPLETE",
                "reason": "Match absent de la base ou ID non reconnu.",
            })
            continue
        name, kickoff, market_rows, is_live = match_data
        kickoff_dt = parse_utc(kickoff)
        if is_live or kickoff_dt is None or kickoff_dt <= now.astimezone(timezone.utc):
            output.append({
                "match_id": match_id, "match_name": name, "kickoff_utc": kickoff,
                "refresh_checked_at_utc": checked_at,
                "market_name": "", "market_status": "MATCH_NOT_ELIGIBLE_PREMATCH", "market_snapshot_utc": "",
                "market_prob_home": "", "market_prob_draw": "", "market_prob_away": "",
                "model_status": prior.get("model_status", "UNKNOWN"),
                "model_probabilities_status": "UNCHANGED_NOT_RECALCULATED",
                "targeted_refresh_status": "INCOMPLETE",
                "reason": "Match deja commence, en direct, ou date de coup d'envoi invalide.",
            })
            continue
        candidate_snapshots = []
        for market_name, odds_rows in market_rows.items():
            changed_at = changed_after.get((str(match_id), market_name))
            # Without a trustworthy change timestamp, never reuse an older snapshot.
            if changed_at is None:
                continue
            candidate = latest_market_snapshot(
                odds_rows, name, kickoff, now, not_before=changed_at,
            )
            if candidate:
                candidate_snapshots.append((candidate[0], market_name, candidate[1]))
        snapshot = max(candidate_snapshots, key=lambda item: item[0]) if candidate_snapshots else None
        common = {
            "match_id": match_id, "match_name": name, "kickoff_utc": kickoff,
            "refresh_checked_at_utc": checked_at,
            "model_status": prior.get("model_status", "NO_PRIOR_PREDICTION"),
            "model_probabilities_status": "UNCHANGED_NOT_RECALCULATED",
        }
        if snapshot is None:
            output.append({
                **common, "market_name": "", "market_status": "NO_COMPLETE_1X2_SNAPSHOT",
                "market_snapshot_utc": "", "market_prob_home": "",
                "market_prob_draw": "", "market_prob_away": "",
                "targeted_refresh_status": "INCOMPLETE",
                "reason": "Aucun snapshot 1X2 complet exploitable apres changement.",
            })
        else:
            stamp, market_name, probs = snapshot
            stamp_dt = parse_utc(stamp)
            age_minutes = (
                (now.astimezone(timezone.utc) - stamp_dt).total_seconds() / 60
                if stamp_dt is not None else float("inf")
            )
            if age_minutes > MAX_MARKET_SNAPSHOT_AGE_MINUTES:
                output.append({
                    **common, "market_name": market_name,
                    "market_status": "STALE_PREMATCH_1X2_SNAPSHOT",
                    "market_snapshot_utc": stamp,
                    "market_prob_home": "", "market_prob_draw": "", "market_prob_away": "",
                    "targeted_refresh_status": "INCOMPLETE",
                    "reason": (
                        f"Snapshot 1X2 trop ancien ({age_minutes:.1f} min; "
                        f"seuil {MAX_MARKET_SNAPSHOT_AGE_MINUTES} min); "
                        "aucune actualisation exploitable."
                    ),
                })
            else:
                output.append({
                    **common, "market_name": market_name, "market_status": "UPDATED_FROM_LATEST_DB_SNAPSHOT",
                    "market_snapshot_utc": stamp,
                    "market_prob_home": round(probs["HOME"], 6),
                    "market_prob_draw": round(probs["DRAW"], 6),
                    "market_prob_away": round(probs["AWAY"], 6),
                    "targeted_refresh_status": "MARKET_ONLY_UPDATED",
                    "reason": "Cotes 1X2 actualisees; probabilites du modele conservees.",
                })
    return output



def _daily_probability_vector(values):
    """Validate a CSV probability vector, correcting only six-decimal export drift.

    CSV probabilities are serialized to six decimal places. Three independently
    rounded values can therefore differ from 1 by up to 1.5e-6. Renormalize
    only that tiny serialization error; reject materially invalid vectors.
    """
    parsed = {key: float(value) for key, value in values.items()}
    total = sum(parsed.values())
    if abs(total - 1.0) <= 2e-6 and total > 0.0 and total != 1.0:
        parsed = {key: value / total for key, value in parsed.items()}
    return validate_probability_map(parsed)


def _daily_model_probabilities(row):
    """Return the exact feedback-calibrated model vector used by daily consensus."""
    return _daily_probability_vector({
        "HOME": row.get("model_calibrated_prob_home") or row.get("model_raw_prob_home"),
        "DRAW": row.get("model_calibrated_prob_draw") or row.get("model_raw_prob_draw"),
        "AWAY": row.get("model_calibrated_prob_away") or row.get("model_raw_prob_away"),
    })


def _daily_raw_model_probabilities(row):
    return _daily_probability_vector({
        "HOME": row.get("model_raw_prob_home"),
        "DRAW": row.get("model_raw_prob_draw"),
        "AWAY": row.get("model_raw_prob_away"),
    })


def _set_daily_model_only(row, market_status, snapshot_utc="", age_minutes=""):
    model_probs = _daily_model_probabilities(row)
    row["market_status"] = market_status
    row["market_snapshot_utc"] = snapshot_utc or ""
    row["market_snapshot_age_minutes"] = age_minutes if age_minutes != "" else ""
    row["market_prob_home"] = ""
    row["market_prob_draw"] = ""
    row["market_prob_away"] = ""
    row["consensus_method"] = "MODEL_ONLY_NO_FRESH_MARKET"
    row["prob_home"] = round(model_probs["HOME"], 6)
    row["prob_draw"] = round(model_probs["DRAW"], 6)
    row["prob_away"] = round(model_probs["AWAY"], 6)
    row["prediction_1x2"] = max(model_probs, key=model_probs.get)
    row["consensus_market_gap_pp"] = ""
    row["max_abs_edge_pp"] = ""
    row["comparison_status"] = "NO_MARKET"
    row["action_status"] = prediction_action_status(
        row.get("history_quality", ""),
        "NO_MARKET",
        row.get("model_status", "EXPERIMENTAL"),
    )
    row["probability_integrity_status"] = "VALID_SIMPLEX"


def apply_refresh_to_daily_sample(
    refresh_rows, daily_predictions_path=DAILY_PREDICTIONS_PATH
):
    """Apply verified market-only refreshes to the exact CSV consumed by Telegram.

    Model probabilities and SQLite are never written. If a post-change complete
    market is unavailable, the previous market snapshot is invalidated so it
    cannot silently remain the basis of the daily consensus.
    """
    if not refresh_rows:
        return {
            "updated": 0, "invalidated": 0, "removed_ineligible": 0,
            "unchanged": 0, "unmatched_refresh_rows": 0,
        }

    path = Path(daily_predictions_path)
    if not path.is_file():
        raise FileNotFoundError(f"Tableau quotidien absent : {path}")

    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames
        daily_rows = list(reader)
    if not fieldnames:
        raise RuntimeError("Schéma du tableau quotidien absent; actualisation bloquée.")

    refresh_by_id = {}
    for refresh in refresh_rows:
        match_id = str(refresh.get("match_id") or "")
        if not match_id:
            continue
        if match_id in refresh_by_id:
            raise RuntimeError("Identifiant de match dupliqué dans le rapport de rafraîchissement.")
        refresh_by_id[match_id] = refresh

    daily_ids = set()
    for row in daily_rows:
        match_id = str(row.get("match_id") or "")
        if not match_id:
            raise RuntimeError("Identifiant de match absent du tableau quotidien.")
        if match_id in daily_ids:
            raise RuntimeError("Identifiant de match dupliqué dans le tableau quotidien.")
        daily_ids.add(match_id)

    # Preserve the previously validated market learner when the current run's
    # retraining candidate was rejected; this mirrors daily_fixture_sample.py.
    market_feedback = load_validated_market_calibrator()
    updated = invalidated = removed_ineligible = unchanged = 0
    output_rows = []
    for row in daily_rows:
        refresh = refresh_by_id.get(str(row["match_id"]))
        if refresh is None:
            output_rows.append(row)
            unchanged += 1
            continue

        before = dict(row)
        status = refresh.get("targeted_refresh_status")
        snapshot_value = refresh.get("market_snapshot_utc") or ""
        snapshot_dt = parse_utc(snapshot_value)
        checked_dt = (
            parse_utc(refresh.get("refresh_checked_at_utc"))
            or datetime.now(timezone.utc)
        )
        age_minutes = (
            round((checked_dt - snapshot_dt).total_seconds() / 60, 2)
            if snapshot_dt is not None else ""
        )

        if refresh.get("market_status") == "MATCH_NOT_ELIGIBLE_PREMATCH":
            # A live/started fixture or an invalid kickoff must not reach Telegram.
            removed_ineligible += 1
            continue

        model_probs = _daily_model_probabilities(row)
        if status == "MARKET_ONLY_UPDATED":
            kickoff_dt = parse_utc(row.get("kickoff_utc") or refresh.get("kickoff_utc"))
            invalid_snapshot = (
                snapshot_dt is None
                or kickoff_dt is None
                or snapshot_dt > kickoff_dt
                or snapshot_dt > checked_dt
            )
            stale_snapshot = (
                snapshot_dt is not None
                and (age_minutes < 0 or age_minutes > MAX_MARKET_SNAPSHOT_AGE_MINUTES)
            )
            if invalid_snapshot:
                _set_daily_model_only(
                    row, "INVALID_PREMATCH_1X2_SNAPSHOT", snapshot_value, ""
                )
                invalidated += 1
            elif stale_snapshot:
                _set_daily_model_only(
                    row, "STALE_PREMATCH_1X2_SNAPSHOT", snapshot_value, age_minutes
                )
                invalidated += 1
            else:
                market_probs = validate_probability_map({
                    "HOME": refresh.get("market_prob_home"),
                    "DRAW": refresh.get("market_prob_draw"),
                    "AWAY": refresh.get("market_prob_away"),
                })
                raw_model_probs = _daily_raw_model_probabilities(row)
                if market_feedback:
                    consensus = apply_market_calibrator(
                        raw_model_probs, market_probs, market_feedback
                    )
                    consensus_method = "VALIDATED_MARKET_DIVERGENCE_LEARNER"
                else:
                    consensus = market_anchored_probabilities(model_probs, market_probs)
                    consensus_method = (
                        "85_PERCENT_MARKET_15_PERCENT_FEEDBACK_CALIBRATED_MODEL"
                        if row.get("feedback_status") == "FEEDBACK_ACTIVE_VALIDATED_ON_CHRONOLOGICAL_HOLDOUT"
                        else "85_PERCENT_MARKET_15_PERCENT_EXPERIMENTAL_MODEL"
                    )
                canonical_stamp = snapshot_dt.isoformat()
                previous_stamp = str(row.get("market_snapshot_utc") or "")
                row["market_status"] = "AVAILABLE"
                # Snapshot age is metadata; retain it when the snapshot itself is unchanged.
                if canonical_stamp != previous_stamp:
                    row["market_snapshot_age_minutes"] = age_minutes
                row["market_snapshot_utc"] = canonical_stamp
                row["market_prob_home"] = round(market_probs["HOME"], 6)
                row["market_prob_draw"] = round(market_probs["DRAW"], 6)
                row["market_prob_away"] = round(market_probs["AWAY"], 6)
                row["consensus_method"] = consensus_method
                row["prob_home"] = round(consensus["HOME"], 6)
                row["prob_draw"] = round(consensus["DRAW"], 6)
                row["prob_away"] = round(consensus["AWAY"], 6)
                row["prediction_1x2"] = max(consensus, key=consensus.get)
                row["max_abs_edge_pp"] = round(
                    max(abs(model_probs[label] - market_probs[label])
                        for label in CLASSES) * 100, 2
                )
                if "raw_model_market_gap_pp" in row:
                    row["raw_model_market_gap_pp"] = round(
                        max(abs(raw_model_probs[label] - market_probs[label])
                            for label in CLASSES) * 100, 2
                    )
                row["consensus_market_gap_pp"] = round(
                    max(abs(consensus[label] - market_probs[label])
                        for label in CLASSES) * 100, 2
                )
                row["comparison_status"] = market_comparison_status(
                    model_probs, market_probs
                )
                row["action_status"] = prediction_action_status(
                    row.get("history_quality", ""),
                    row["comparison_status"],
                    row.get("model_status", "EXPERIMENTAL"),
                )
                row["probability_integrity_status"] = "VALID_SIMPLEX"
                if row != before:
                    updated += 1
                else:
                    unchanged += 1
        else:
            market_status = (
                refresh.get("market_status") or "NO_COMPLETE_1X2_SNAPSHOT"
            )
            _set_daily_model_only(
                row, market_status, snapshot_value, age_minutes
            )
            if row != before:
                invalidated += 1
            else:
                unchanged += 1
        output_rows.append(row)

    unmatched_refresh_rows = len(set(refresh_by_id) - daily_ids)
    if updated or invalidated or removed_ineligible:
        temporary = path.with_name(path.name + ".tmp")
        with temporary.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(output_rows)
        temporary.replace(path)

    return {
        "updated": updated,
        "invalidated": invalidated,
        "removed_ineligible": removed_ineligible,
        "unchanged": unchanged,
        "unmatched_refresh_rows": unmatched_refresh_rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DB_PATH)
    parser.add_argument("--changes", type=Path, default=CHANGES_PATH)
    parser.add_argument("--predictions", type=Path, default=PREDICTIONS_PATH)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    args = parser.parse_args()
    for path in (args.db, args.changes, args.predictions):
        if not path.is_file():
            parser.error(f"Fichier requis absent : {path}")
    rows = build_targeted_refresh(args.db, args.changes, args.predictions)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    daily_summary = apply_refresh_to_daily_sample(rows)
    print("TABLEAU QUOTIDIEN TELEGRAM :", daily_summary)
    updated = sum(row["targeted_refresh_status"] == "MARKET_ONLY_UPDATED" for row in rows)
    print(f"MATCHS CIBLES : {len(rows)}")
    print(f"MARCHES 1X2 ACTUALISES : {updated}")
    print(f"MODELE NON REENTRAINE : {len(rows)} (probabilites existantes conservees)")
    print(f"RAPPORT : {args.output}")


if __name__ == "__main__":
    main()
