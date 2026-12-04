"""Predictions quotidiennes dynamiques depuis les fixtures Betclic en base."""
import csv
import json
from collections import Counter
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
from pathlib import Path

import joblib
from sklearn.linear_model import LogisticRegression

from baseline_market_evaluation import CLASSES, validate_probability_map
from team_form_model_experiment import (
    DB_PATH, MODEL_PATH, build_team_dataset, build_upcoming_dataset,
    market_comparison_status, prediction_action_status,
    load_history_from_db, split_team_keys,
)
from goal_markets import predict_goal_markets
from prediction_feedback_learning import apply_calibrator, load_and_fit, load_validated_calibrator
from market_divergence_learning import apply_market_calibrator, load_validated_market_calibrator

# Le rapport quotidien conserve les cinq derniers resultats et les sources contextuelles.
OUT = Path("reports/todays_sample_predictions.csv")
DAILY_TIMEZONE = ZoneInfo("Africa/Douala")
MAX_MARKET_SNAPSHOT_AGE_MINUTES = 120
# Garde-fou provisoire : le modele experimental ne pese que 15% face au marche.
MODEL_BLEND_WEIGHT = 0.15
CONSENSUS_NOTE = (
    "Consensus indicatif 85% marche / 15% modele experimental; calibrateur feedback "
    "applique uniquement apres validation chronologique; probabilites brutes conservees."
)


def select_daily_fixtures(fixtures, now=None):
    """Conserve les matchs du jour civil local Africa/Douala."""
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    local_day = now.astimezone(DAILY_TIMEZONE).date()
    selected = []
    for fixture in fixtures:
        kickoff = fixture.get("kickoff")
        if not isinstance(kickoff, datetime):
            continue
        if kickoff.tzinfo is None:
            kickoff = kickoff.replace(tzinfo=timezone.utc)
        if kickoff.astimezone(DAILY_TIMEZONE).date() == local_day:
            selected.append(fixture)
    return selected


def probabilities(model, vector):
    result = {label: 0.0 for label in CLASSES}
    for label, value in zip(model.classes_, model.predict_proba([vector])[0]):
        result[label] = float(value)
    return validate_probability_map(result)


def extract_market_snapshot(fixture, now=None, max_age_minutes=MAX_MARKET_SNAPSHOT_AGE_MINUTES):
    """Expose le snapshot 1X2 exact utilise pour la comparaison, avec son age."""
    empty = {
        "market_status": "NO_COMPLETE_PREMATCH_1X2",
        "market_snapshot_utc": "",
        "market_snapshot_age_minutes": "",
        "market_prob_home": "",
        "market_prob_draw": "",
        "market_prob_away": "",
    }
    snapshot = fixture.get("market_snapshot")
    if not snapshot:
        return empty, None

    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    try:
        stamp, _market_name, raw_probs = snapshot
        if not isinstance(stamp, datetime):
            stamp = datetime.fromisoformat(str(stamp).replace("Z", "+00:00"))
        if stamp.tzinfo is None:
            stamp = stamp.replace(tzinfo=timezone.utc)
        stamp = stamp.astimezone(timezone.utc)
        now_utc = now.astimezone(timezone.utc)
        if stamp > now_utc:
            raise ValueError("Snapshot marche posterieur a l'heure de generation.")
        market_probs = validate_probability_map(raw_probs)
        age_minutes = round((now_utc - stamp).total_seconds() / 60, 2)
        if age_minutes > max_age_minutes:
            return ({
                "market_status": "STALE_PREMATCH_1X2_SNAPSHOT",
                "market_snapshot_utc": stamp.isoformat(),
                "market_snapshot_age_minutes": age_minutes,
                "market_prob_home": "",
                "market_prob_draw": "",
                "market_prob_away": "",
            }, None)
    except (TypeError, ValueError, KeyError, IndexError, AttributeError, OverflowError):
        return {**empty, "market_status": "INVALID_PREMATCH_1X2_SNAPSHOT"}, None

    return ({
        "market_status": "AVAILABLE",
        "market_snapshot_utc": stamp.isoformat(),
        "market_snapshot_age_minutes": age_minutes,
        "market_prob_home": round(market_probs["HOME"], 6),
        "market_prob_draw": round(market_probs["DRAW"], 6),
        "market_prob_away": round(market_probs["AWAY"], 6),
    }, market_probs)


def market_anchored_probabilities(model_probs, market_probs, model_weight=MODEL_BLEND_WEIGHT):
    """Consensus prudent; conserve les probabilites brutes ailleurs pour audit.

    Le marche pese 85% tant que le modele n'est pas valide/calibre. Sans cote
    pre-match fraiche, aucune fusion n'est effectuee.
    """
    model_probs = validate_probability_map(model_probs)
    if market_probs is None:
        return model_probs.copy()
    if not 0.0 <= model_weight <= 1.0:
        raise ValueError("model_weight doit etre compris entre 0 et 1")
    market_probs = validate_probability_map(market_probs)
    blended = {
        label: model_weight * model_probs[label]
        + (1.0 - model_weight) * market_probs[label]
        for label in CLASSES
    }
    return validate_probability_map(blended)



def calibrator_provenance(candidate, previous):
    """Expose whether the active calibrator was trained now or restored.

    A failed current retraining attempt must not be confused with an older
    calibrator that independently passed the immutable validation gates.
    """
    if candidate and candidate.get("model") is not None:
        return {
            "active": candidate,
            "training_status": candidate.get("status", {}).get("status", "UNKNOWN"),
            "active_origin": "CURRENT_RUN_VALIDATED",
        }
    if previous and previous.get("model") is not None:
        return {
            "active": previous,
            "training_status": (candidate or {}).get("status", {}).get("status", "UNKNOWN"),
            "active_origin": "PREVIOUSLY_VALIDATED",
        }
    return {
        "active": None,
        "training_status": (candidate or {}).get("status", {}).get("status", "UNKNOWN"),
        "active_origin": "NONE",
    }


def load_market_divergence_training_status(
    path=Path("reports/market_divergence_learning_status.json"),
):
    """Read the current run's candidate-training status without trusting it as active."""
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return str(payload.get("status") or "UNKNOWN")
    except (OSError, ValueError, TypeError):
        return "STATUS_REPORT_UNAVAILABLE"


def main():
    if not MODEL_PATH.exists():
        raise SystemExit("MODELE ABSENT : executer team_form_model_experiment.py avant ce script.")

    payload = joblib.load(MODEL_PATH)
    model = payload["model"]
    feedback_calibrator = load_validated_calibrator()
    market_feedback = load_validated_market_calibrator()
    market_divergence_training_status = load_market_divergence_training_status()
    print("CALIBRATEUR FEEDBACK RESTAURE :", (feedback_calibrator or {}).get("status", {}).get("status", "NOT_AVAILABLE"))
    print("CALIBRATEUR DIVERGENCE RESTAURE :", (market_feedback or {}).get("status", {}).get("status", "NOT_AVAILABLE"))
    print("CANDIDAT APPRENTISSAGE DIVERGENCE :", market_divergence_training_status)
    upcoming, rejected = build_upcoming_dataset(DB_PATH)
    samples, _ = build_team_dataset(DB_PATH)
    counts = Counter(row["outcome"] for row in samples)

    balanced_model = None
    if len(samples) >= 6 and all(counts[label] >= 1 for label in CLASSES):
        balanced_model = LogisticRegression(
            C=0.1, solver="lbfgs", max_iter=2000,
            random_state=42, class_weight="balanced",
        )
        balanced_model.fit(
            [row["features"] for row in samples],
            [row["outcome"] for row in samples],
        )

    # Le même calibrateur validé doit aussi alimenter le tableau Telegram.
    # En dessous des seuils ou sans gain hors période, apply_calibrator est neutre.
    feedback = load_and_fit(DB_PATH)
    feedback_provenance = calibrator_provenance(feedback, feedback_calibrator)
    active_feedback = feedback_provenance["active"]
    active_feedback_status = (active_feedback or {}).get("status", {}).get("status", "NOT_ACTIVE")
    active_feedback_created_at = (active_feedback or {}).get("created_at_utc", "")
    market_feedback_status = (market_feedback or {}).get("status", {}).get("status", "NOT_ACTIVE")
    market_feedback_origin = "PREVIOUSLY_VALIDATED" if market_feedback else "NONE"
    now = datetime.now(timezone.utc)
    daily_upcoming = select_daily_fixtures(upcoming, now)
    history = load_history_from_db(DB_PATH)
    rows = []
    for fixture in daily_upcoming:
        vector = fixture["features"]
        raw_probs = probabilities(model, vector)
        calibrated_probs = validate_probability_map(apply_calibrator(raw_probs, active_feedback))
        balanced = probabilities(balanced_model, vector) if balanced_model else None
        home_key, away_key = split_team_keys(fixture["match_name"])
        goals = predict_goal_markets(history, home_key, away_key, fixture["kickoff"])
        market_fields, market_probs = extract_market_snapshot(fixture, now)
        # Le grand ecart reste mesure sur le modele brut; le consensus ne masque pas l'anomalie.
        comparison_status = market_comparison_status(calibrated_probs, market_probs)
        # Le calibrateur de divergence, s il est valide, apprend directement
        # le signal conjoint modele brut + marche. Sinon, consensus prudent existant.
        learned_consensus = apply_market_calibrator(raw_probs, market_probs, market_feedback)
        if market_feedback and market_probs and learned_consensus:
            consensus = learned_consensus
            consensus_method = "VALIDATED_MARKET_DIVERGENCE_LEARNER"
        else:
            consensus = market_anchored_probabilities(calibrated_probs, market_probs)
            consensus_method = (("85_PERCENT_MARKET_15_PERCENT_FEEDBACK_CALIBRATED_MODEL"
                                 if active_feedback else "85_PERCENT_MARKET_15_PERCENT_EXPERIMENTAL_MODEL")
                                if market_probs else
                                ("VALIDATED_FEEDBACK_CALIBRATOR_MODEL_ONLY" if active_feedback
                                 else "MODEL_ONLY_NO_FRESH_MARKET"))
        raw_gap_pp = round(max(abs(raw_probs[label] - market_probs[label])
            for label in CLASSES) * 100, 2) if market_probs else ""
        calibrated_gap_pp = round(max(abs(calibrated_probs[label] - market_probs[label])
            for label in CLASSES) * 100, 2) if market_probs else ""
        consensus_gap_pp = round(max(abs(consensus[label] - market_probs[label])
            for label in CLASSES) * 100, 2) if market_probs else ""
        forecast_generated_at = datetime.now(timezone.utc)
        row = {
            "competition_name": fixture.get("competition_name") or "Championnat non renseigné",
            "generated_at_utc": forecast_generated_at.isoformat(),
            "match_id": fixture["match_id"],
            "match_name": fixture["match_name"],
            "kickoff_utc": fixture["kickoff"].isoformat(),
            "prediction_1x2": max(consensus, key=consensus.get),
            "prob_home": round(consensus["HOME"], 6),
            "prob_draw": round(consensus["DRAW"], 6),
            "prob_away": round(consensus["AWAY"], 6),
            "model_raw_prob_home": round(raw_probs["HOME"], 6),
            "model_raw_prob_draw": round(raw_probs["DRAW"], 6),
            "model_raw_prob_away": round(raw_probs["AWAY"], 6),
            "model_calibrated_prob_home": round(calibrated_probs["HOME"], 6),
            "model_calibrated_prob_draw": round(calibrated_probs["DRAW"], 6),
            "model_calibrated_prob_away": round(calibrated_probs["AWAY"], 6),
            "feedback_status": active_feedback_status,
            "feedback_training_status": feedback_provenance["training_status"],
            "feedback_active_origin": feedback_provenance["active_origin"],
            "feedback_calibrator_created_at_utc": active_feedback_created_at,
            "feedback_history_n": feedback["status"]["history_n"],
            "consensus_method": consensus_method,
            "market_divergence_learning_status": market_feedback_status,
            "market_divergence_training_status": market_divergence_training_status,
            "market_divergence_active_origin": market_feedback_origin,
            "consensus_market_gap_pp": consensus_gap_pp,
            "balanced_prediction": max(balanced, key=balanced.get) if balanced else "",
            "balanced_prob_home": round(balanced["HOME"], 6) if balanced else "",
            "balanced_prob_draw": round(balanced["DRAW"], 6) if balanced else "",
            "balanced_prob_away": round(balanced["AWAY"], 6) if balanced else "",
            "training_n": payload.get("training_n", len(samples)),
            "training_classes": str(payload.get("class_counts", dict(counts))),
            "model_status": payload.get("status", "EXPERIMENTAL"),
            "validation_status": payload.get("validation_status", "NOT_EVALUATED"),
            "calibration_status": active_feedback_status,
            "base_model_calibration_status": payload.get("calibration_status", "NOT_CALIBRATED"),
            "probability_integrity_status": "VALID_SIMPLEX",
            "balanced_probability_status": "CLASS_WEIGHTED_EXPERIMENTAL_NOT_CALIBRATED" if balanced else "NOT_AVAILABLE",
            "history_quality": fixture["history_quality"],
            "form_matches_home": fixture["form_matches_home"],
            "form_matches_away": fixture["form_matches_away"],
            "form_last5_home_json": json.dumps(fixture.get("form_last5_home", []), ensure_ascii=False),
            "form_last5_away_json": json.dumps(fixture.get("form_last5_away", []), ensure_ascii=False),
            **market_fields,
            "max_abs_edge_pp": calibrated_gap_pp,
            "raw_model_market_gap_pp": raw_gap_pp,
            "comparison_status": comparison_status,
            "action_status": prediction_action_status(
                fixture["history_quality"], comparison_status,
                payload.get("status", "EXPERIMENTAL")),
            "goal_model_status": goals.get("status", "NOT_AVAILABLE"),
            "lambda_home": goals.get("lambda_home", ""),
            "lambda_away": goals.get("lambda_away", ""),
            "goal_history_home_n": goals.get("home_history_n", ""),
            "goal_history_away_n": goals.get("away_history_n", ""),
            "over_1_5": goals.get("OVER_1_5", ""),
            "under_1_5": goals.get("UNDER_1_5", ""),
            "over_2_5": goals.get("OVER_2_5", ""),
            "under_2_5": goals.get("UNDER_2_5", ""),
            "over_3_5": goals.get("OVER_3_5", ""),
            "under_3_5": goals.get("UNDER_3_5", ""),
            "btts_yes": goals.get("BTTS_YES", ""),
            "btts_no": goals.get("BTTS_NO", ""),
            "market_movement_status": fixture.get("market_movement", {}).get("status", "NO_DATA"),
            "market_movement_pattern": fixture.get("market_movement", {}).get("pattern", ""),
            "web_research_status": fixture.get("web_research", {}).get("status", "NOT_TRIGGERED"),
            "web_research_checked_at_utc": fixture.get("web_research", {}).get("checked_at_utc", ""),
            "web_research_items_json": json.dumps(fixture.get("web_research", {}).get("items", []), ensure_ascii=False),
            "feature_definition": payload.get("feature_definition", ""),
            "note": ("Calibrateur de divergence modele/marche valide applique; apprentissage chronologique confirme."
                     if market_feedback and market_probs else
                     CONSENSUS_NOTE if market_probs else
                     "Aucune cote Betclic pre-match fraiche; probabilites modele seules, sans consensus marche."),
        }
        rows.append(row)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else [
        "generated_at_utc", "match_id", "competition_name", "match_name", "kickoff_utc",
        "prediction_1x2", "prob_home", "prob_draw", "prob_away",
        "model_raw_prob_home", "model_raw_prob_draw", "model_raw_prob_away",
        "model_calibrated_prob_home", "model_calibrated_prob_draw", "model_calibrated_prob_away",
        "feedback_status", "feedback_history_n", "consensus_method", "consensus_market_gap_pp",
        "balanced_prediction", "balanced_prob_home", "balanced_prob_draw",
        "balanced_prob_away", "training_n", "training_classes",
        "model_status", "validation_status", "calibration_status",
        "base_model_calibration_status", "probability_integrity_status", "balanced_probability_status",
        "history_quality", "form_matches_home",
        "form_matches_away", "market_status", "market_snapshot_utc",
        "market_snapshot_age_minutes", "market_prob_home", "market_prob_draw",
        "market_prob_away", "max_abs_edge_pp", "comparison_status",
        "action_status", "goal_model_status", "lambda_home", "lambda_away",
        "goal_history_home_n", "goal_history_away_n", "over_1_5", "under_1_5",
        "over_2_5", "under_2_5", "over_3_5", "under_3_5", "btts_yes", "btts_no",
        "market_movement_status", "market_movement_pattern",
        "web_research_status", "feature_definition", "note",
    ]
    with OUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    print("HEURE DE GENERATION UTC :", now.isoformat())
    print("DATE LOCALE DE REFERENCE :", now.astimezone(DAILY_TIMEZONE).date().isoformat())
    print("MATCHS FUTURS ADMISSIBLES AVANT FILTRE JOUR :", len(upcoming))
    print("MATCHS DU JOUR AFRICA/DOUALA :", len(daily_upcoming))
    print("MATCHS FUTURS HORS JOUR EXCLUS :", len(upcoming) - len(daily_upcoming))
    print("PREDICTIONS ADMISSIBLES :", len(rows))
    available_markets = [row for row in rows if row.get("market_status") == "AVAILABLE"]
    stale_markets = [row for row in rows
                     if row.get("market_status") == "STALE_PREMATCH_1X2_SNAPSHOT"]
    market_ages = [float(row["market_snapshot_age_minutes"]) for row in available_markets
                   if row.get("market_snapshot_age_minutes") not in (None, "")]
    stale_ages = [float(row["market_snapshot_age_minutes"]) for row in stale_markets
                  if row.get("market_snapshot_age_minutes") not in (None, "")]
    print("SNAPSHOTS 1X2 VALIDES :", len(available_markets), "/", len(rows))
    print("SNAPSHOTS 1X2 PERIMES :", len(stale_markets),
          "(seuil :", MAX_MARKET_SNAPSHOT_AGE_MINUTES, "min)")
    if market_ages:
        print("AGE MAX SNAPSHOT 1X2 VALIDE (MIN) :", max(market_ages))
    if stale_ages:
        print("AGE MAX SNAPSHOT 1X2 PERIME (MIN) :", max(stale_ages))
    print("EXCLUSIONS DONNEES/HISTORIQUE :", rejected)
    print("COUVERTURE CLASSES ENTRAINEMENT :", dict(counts))
    print("STATUT MODELE :", payload.get("status", "EXPERIMENTAL"))
    print("STATUT CALIBRATION FEEDBACK :", feedback["status"]["status"])
    print("HISTORIQUE FEEDBACK UNIQUE :", feedback["status"]["history_n"])
    print("CSV :", OUT)


if __name__ == "__main__":
    main()
