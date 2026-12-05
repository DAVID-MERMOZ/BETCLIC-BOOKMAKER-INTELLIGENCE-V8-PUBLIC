"""Modele de forme des equipes: validation chronologique walk-forward."""
import csv
import hashlib
from difflib import SequenceMatcher
import json
import sqlite3
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
from pathlib import Path

import joblib
import sklearn
from sklearn.linear_model import LogisticRegression

from baseline_market_evaluation import (
    CLASSES, MARKET, build_dataset, classify_selection, fair_probs, parse_utc, score_metrics, validate_probability_map, split_teams as split_teams_norm,
)
from match_results_report import norm as canonical_team_norm, squad_profile, split_teams
from goal_markets import predict_goal_markets
from odds_movement import summarize_1x2_movement
from odds_news_research import research_match_news
from prediction_feedback_learning import apply_calibrator, load_and_fit, load_validated_calibrator
from market_divergence_learning import (apply_market_calibrator, load_and_fit_market_divergence, load_validated_market_calibrator)
from prediction_history import ensure_schema as ensure_prediction_history_schema
from provider_result_training_dataset import load_provider_result_matches, load_manual_validated_result_rows


def team_key(name):
    """Normalisation canonique avec séparation stricte des équipes F/jeunes/réserve."""
    profile = ",".join(sorted(squad_profile(name)))
    return canonical_team_norm(name) + "|" + profile


DB_PATH = Path("data/betclic_history.db")
PREDICTIONS_PATH = Path("reports/team_form_predictions.csv")
MODEL_PATH = Path("artifacts/team_form_model.joblib")
ROLLING_N = 5
MIN_PRIOR_MATCHES = 3
MIN_TRAINING_MATCHES = 80
MIN_CLASS_COUNT_FOR_LOO = 2
PREMATCH_TIMEZONE = ZoneInfo("Africa/Douala")


def team_form(history, team, kickoff, minimum_matches=MIN_PRIOR_MATCHES):
    key = team_key(team)
    prior = [r for r in history if r["date"] < kickoff and
             (r["home"] == key or r["away"] == key)]
    prior.sort(key=lambda r: r["date"])
    prior = prior[-ROLLING_N:]
    if len(prior) < minimum_matches:
        return None
    points, scored, conceded = [], [], []
    for r in prior:
        is_home = r["home"] == key
        gf = r["hg"] if is_home else r["ag"]
        ga = r["ag"] if is_home else r["hg"]
        scored.append(gf)
        conceded.append(ga)
        points.append(3 if gf > ga else 1 if gf == ga else 0)
    n = len(prior)
    return [sum(points) / n, sum(scored) / n, sum(conceded) / n,
            (sum(scored) - sum(conceded)) / n]


def _summarize_team_matches(prior, key):
    """Resume les performances d'une equipe sur une liste de matchs deja filtres."""
    points, scored, conceded = [], [], []
    for row in prior:
        is_home = row["home"] == key
        gf = row["hg"] if is_home else row["ag"]
        ga = row["ag"] if is_home else row["hg"]
        scored.append(gf)
        conceded.append(ga)
        points.append(3 if gf > ga else 1 if gf == ga else 0)
    n = len(prior)
    return [sum(points) / n, sum(scored) / n, sum(conceded) / n,
            (sum(scored) - sum(conceded)) / n]


def team_form_features(history, team, kickoff, venue, minimum_matches=MIN_PRIOR_MATCHES):
    """Combine forme globale et forme au lieu pertinent, sans regarder le futur.

    venue='HOME' pour l'equipe qui recoit, 'AWAY' pour l'equipe visiteuse.
    La forme au lieu est neutralisee vers la forme globale si moins de 2
    observations pertinentes existent, afin d'eviter une statistique trop fragile.
    """
    key = team_key(team)
    overall = team_form(history, team, kickoff, minimum_matches)
    if overall is None:
        return None
    if venue not in ("HOME", "AWAY"):
        raise ValueError("venue doit etre HOME ou AWAY")
    venue_rows = [row for row in history
                  if row["date"] < kickoff and
                  ((venue == "HOME" and row["home"] == key) or
                   (venue == "AWAY" and row["away"] == key))]
    venue_rows.sort(key=lambda row: row["date"])
    venue_rows = venue_rows[-ROLLING_N:]
    venue_form = (_summarize_team_matches(venue_rows, key)
                  if len(venue_rows) >= 2 else overall)
    return overall + venue_form



def team_last_five_details(history, team, kickoff):
    """Cinq derniers matchs termines avant le coup d'envoi, sans fuite temporelle."""
    key = team_key(team)
    prior = [row for row in history if row["date"] < kickoff
             and (row["home"] == key or row["away"] == key)]
    prior.sort(key=lambda row: row["date"], reverse=True)
    details = []
    for row in prior[:ROLLING_N]:
        is_home = row["home"] == key
        gf = row["hg"] if is_home else row["ag"]
        ga = row["ag"] if is_home else row["hg"]
        outcome = "W" if gf > ga else "D" if gf == ga else "L"
        details.append({"date_utc": row["date"].isoformat(),
                        "opponent": row["away"] if is_home else row["home"],
                        "venue": "HOME" if is_home else "AWAY",
                        "score_for": gf, "score_against": ga,
                        "outcome": outcome,
                        "points": 3 if outcome == "W" else 1 if outcome == "D" else 0})
    return details


def team_prior_match_count(history, team, kickoff):
    key = team_key(team)
    return min(ROLLING_N, sum(
        1 for row in history
        if row["date"] < kickoff and (row["home"] == key or row["away"] == key)
    ))


def _history_from_provider_rows(rows):
    """Déduplique les sources et exclut les scores contradictoires.

    L'identité d'un match est fondée sur l'heure, les deux équipes et leur
    profil d'effectif. Les buts sont remis dans un ordre canonique domicile/
    extérieur pour reconnaître une même rencontre même si un fournisseur
    inverse l'ordre des équipes. Si les scores divergent, la rencontre entière
    est exclue de l'historique de forme.
    """
    grouped = defaultdict(set)
    for date, home, away, hg, ag in rows:
        stamp = parse_utc(date)
        if stamp is None or not home or not away:
            continue
        if squad_profile(home) != squad_profile(away):
            continue
        try:
            home_goals, away_goals = int(hg), int(ag)
        except (TypeError, ValueError, OverflowError):
            continue
        if home_goals < 0 or away_goals < 0:
            continue
        home_key, away_key = team_key(home), team_key(away)
        if home_key == away_key:
            continue
        if home_key < away_key:
            canonical_home, canonical_away = home_key, away_key
            canonical_hg, canonical_ag = home_goals, away_goals
        else:
            canonical_home, canonical_away = away_key, home_key
            canonical_hg, canonical_ag = away_goals, home_goals
        # Les fournisseurs peuvent annoncer des coups d'envoi légèrement
        # différents pour la même rencontre. Regrouper par jour et paire d'équipes
        # évite de compter deux fois le même résultat. Une éventuelle double
        # confrontation le même jour est traitée prudemment comme ambiguë.
        identity = (stamp.replace(hour=0, minute=0, second=0, microsecond=0),
                    canonical_home, canonical_away)
        grouped[identity].add((canonical_hg, canonical_ag))

    history = []
    for (stamp, home_key, away_key), score_pairs in grouped.items():
        if len(score_pairs) != 1:
            continue
        hg, ag = next(iter(score_pairs))
        history.append({"date": stamp, "home": home_key, "away": away_key,
                        "hg": hg, "ag": ag})
    history.sort(key=lambda row: row["date"])
    return history

def load_history(conn):
    """Charge l'historique global des résultats fournisseurs terminés.

    Les résultats bruts servent uniquement aux variables de forme antérieures.
    Ils ne deviennent pas des labels Betclic : les labels d'entraînement restent
    limités aux fixtures canoniques rapprochées sans ambiguïté par le crosswalk.
    Les doublons inter-fournisseurs sont regroupés par date et paire d'équipes;
    tout désaccord de score exclut la rencontre de l'historique.
    """
    rows = list(conn.execute("""
        SELECT utc_date, home_team, away_team, home_score, away_score
        FROM provider_results
        WHERE upper(status)='FINISHED'
          AND utc_date IS NOT NULL
          AND home_team IS NOT NULL AND away_team IS NOT NULL
          AND home_score IS NOT NULL AND away_score IS NOT NULL
    """).fetchall())
    # Les résultats validés manuellement utilisent le nom Betclic canonique
    # et ne sont ajoutés qu'après vérification humaine de deux sources minimum.
    for manual in load_manual_validated_result_rows(conn):
        home, away = split_teams(manual["match_name"])
        if home and away:
            rows.append((manual["match_date"], home, away,
                         manual["home_score"], manual["away_score"]))
    return _history_from_provider_rows(rows)


def build_team_dataset(db_path=DB_PATH):
    """Construit les labels depuis les scores fournisseurs reliés sans ambiguïté.

    Contrairement à l'ancien chemin, les résultats récupérés via les fournisseurs
    n'ont pas besoin d'être re-saisis comme validations humaines. Les cotes et
    les features restent rattachées à l'identifiant canonique Betclic.
    """
    path = Path(db_path)
    with sqlite3.connect(f"file:{path.resolve()}?mode=ro", uri=True) as conn:
        fixtures = load_provider_result_matches(conn)
        # Historique fournisseur global pour les variables de forme;
        # les étiquettes restent exclusivement les fixtures canoniques ci-dessus.
        history = load_history(conn)

    samples = []
    rejected = defaultdict(int)
    for fixture in fixtures:
        kickoff = parse_utc(fixture["match_date"])
        home, away = split_teams(fixture["match_name"])
        hs, aws = fixture["home_score"], fixture["away_score"]
        if kickoff is None or not home or not away:
            rejected["invalid_fixture"] += 1
            continue
        home_form = team_form(history, home, kickoff)
        away_form = team_form(history, away, kickoff)
        if home_form is None or away_form is None:
            rejected["insufficient_prior_form"] += 1
            continue
        outcome = "HOME" if hs > aws else "AWAY" if hs < aws else "DRAW"
        samples.append({"match_id": fixture["match_id"], "kickoff": kickoff,
                        "outcome": outcome,
                        "features": team_form_features(history, home, kickoff, "HOME")
                                    + team_form_features(history, away, kickoff, "AWAY"),
                        "result_sources": fixture["providers"]})
    return sorted(samples, key=lambda r: (r["kickoff"], r["match_id"])), dict(rejected)



def build_oof_market_rows(samples, db_path=DB_PATH):
    """Pair OOF fixtures with Betclic odds directly, without requiring a human
    validated_match_links row. The fixture ID remains the canonical Betclic ID;
    only a complete same-timestamp 1X2 snapshot strictly before kickoff is used.
    """
    diagnostics = {"sample_fixtures": len(samples), "matched_fixture_ids": 0,
                   "complete_prematch_1x2": 0, "missing_fixture": 0,
                   "no_complete_prematch_1x2": 0, "invalid_fixture_time": 0}
    output = []
    if not Path(db_path).is_file():
        diagnostics["database_missing"] = 1
        return output, diagnostics

    with sqlite3.connect(f"file:{Path(db_path).resolve()}?mode=ro", uri=True) as conn:
        conn.execute("PRAGMA query_only=ON")
        for sample in samples:
            match_id = str(sample["match_id"])
            fixture = conn.execute(
                "SELECT match_name, match_date FROM matches WHERE match_id=?",
                (match_id,),
            ).fetchone()
            if not fixture:
                diagnostics["missing_fixture"] += 1
                continue
            name, kickoff_raw = fixture
            kickoff = parse_utc(kickoff_raw)
            sample_kickoff = sample.get("kickoff")
            if kickoff is None or sample_kickoff is None or abs(
                (kickoff - sample_kickoff).total_seconds()
            ) > 12 * 3600:
                diagnostics["invalid_fixture_time"] += 1
                continue
            diagnostics["matched_fixture_ids"] += 1
            home, away = split_teams_norm(name)
            if not home or not away:
                diagnostics["no_complete_prematch_1x2"] += 1
                continue
            odds = conn.execute(
                """SELECT selection_name, odds, collected_at
                   FROM odds_history
                   WHERE match_id=? AND market_name=? AND suspended=0 AND odds>1
                     AND collected_at<?
                   ORDER BY collected_at, id""",
                (match_id, MARKET, kickoff.isoformat()),
            ).fetchall()
            snapshots = defaultdict(dict)
            for selection, price, collected in odds:
                stamp = parse_utc(collected)
                if stamp is None or stamp >= kickoff:
                    continue
                outcome = classify_selection(selection, home, away)
                if outcome is None:
                    continue
                try:
                    price = float(price)
                except (TypeError, ValueError, OverflowError):
                    continue
                if price > 1:
                    snapshots[stamp][outcome] = price
            candidates = [(stamp, fair_probs(prices)) for stamp, prices in snapshots.items()]
            candidates = [(stamp, probs) for stamp, probs in candidates if probs]
            if not candidates:
                diagnostics["no_complete_prematch_1x2"] += 1
                continue
            stamp, probs = max(candidates, key=lambda item: item[0])
            output.append({"match_id": match_id,
                           "market_snapshot_utc": stamp.isoformat(),
                           "probs": probs})
            diagnostics["complete_prematch_1x2"] += 1
    return output, diagnostics


def make_model():
    return LogisticRegression(C=0.1, solver="lbfgs", max_iter=2000,
                              random_state=42)



CALIBRATION_OOF_PATH = Path("reports/team_form_oof_predictions.csv")


def build_calibration_oof_predictions(samples, market_rows=None, initial_train_n=MIN_TRAINING_MATCHES):
    """Build expanding-window forecasts using only outcomes known by forecast time.

    When a timestamped Betclic snapshot exists, the effective forecast time is
    that snapshot time (not kickoff). This prevents using results completed
    after the market quote when training the paired model forecast.
    """
    ordered = sorted(samples, key=lambda row: (row["kickoff"], str(row["match_id"])))
    market_by_id = {str(row["match_id"]): row for row in (market_rows or [])}
    predictions = []
    for current in ordered:
        market = market_by_id.get(str(current["match_id"]))
        market_at = parse_utc(market["market_snapshot_utc"]) if market and market.get("market_snapshot_utc") else None
        # Un résultat n est pas forcément disponible à l heure du coup d envoi.
        # Marge conservatrice de 3h pour exclure les matchs encore en cours.
        effective_cutoff = (market_at - timedelta(hours=3)
                            if market_at is not None else current["kickoff"])
        if market_at is not None and market_at >= current["kickoff"]:
            continue
        train = [row for row in ordered if row["kickoff"] < effective_cutoff]
        train_counts = Counter(row["outcome"] for row in train)
        if len(train) < initial_train_n or not all(train_counts[label] > 0 for label in CLASSES):
            continue
        model = make_model()
        model.fit([row["features"] for row in train],
                  [row["outcome"] for row in train])
        vector = model.predict_proba([current["features"]])[0]
        probabilities = {label: 0.0 for label in CLASSES}
        for label, value in zip(model.classes_, vector):
            probabilities[label] = float(value)
        probabilities = validate_probability_map(probabilities)
        item = {
            "match_key_hash": hashlib.sha256(
                str(current["match_id"]).encode("utf-8")
            ).hexdigest()[:24],
            "kickoff_utc": current["kickoff"].isoformat(),
            "outcome": current["outcome"],
            "prob_home": probabilities["HOME"],
            "prob_draw": probabilities["DRAW"],
            "prob_away": probabilities["AWAY"],
            "base_train_n": len(train),
            "source": "TEAM_FORM_EXPANDING_WINDOW_OOF",
        }
        if market_at is not None:
            item.update({
                "market_snapshot_utc": market_at.isoformat(),
                "market_prob_home": market["probs"]["HOME"],
                "market_prob_draw": market["probs"]["DRAW"],
                "market_prob_away": market["probs"]["AWAY"],
            })
        predictions.append(item)
    return predictions

def write_calibration_oof_predictions(predictions, output=CALIBRATION_OOF_PATH):
    """Replace the OOF calibration dataset atomically; never retain stale rows."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "match_key_hash", "kickoff_utc", "outcome", "prob_home",
        "prob_draw", "prob_away", "base_train_n", "source",
        "market_snapshot_utc", "market_prob_home", "market_prob_draw",
        "market_prob_away",
    ]
    temp = output.with_suffix(output.suffix + ".tmp")
    with temp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(predictions)
        stream.flush()
        import os
        os.fsync(stream.fileno())
    temp.replace(output)
    return len(predictions)


def evaluate(samples, market_rows):
    """Validation walk-forward: chaque prediction utilise uniquement le passe."""
    samples = sorted(samples, key=lambda r: r["kickoff"])
    counts = Counter(r["outcome"] for r in samples)
    result = {"eligible_n": len(samples), "class_counts": dict(counts),
              "validation": "expanding_window_chronological_70_30"}
    if len(samples) < 12:
        result["status"] = "INSUFFICIENT_SAMPLE_FOR_WALK_FORWARD"
        return result

    cut = max(6, int(len(samples) * 0.70))
    predictions = []
    evaluation_groups = []
    # Les rencontres ayant le même coup d'envoi forment un seul lot.
    # Aucune étiquette du lot courant ne peut entrer dans l'entraînement
    # d'une autre rencontre simultanée (fuite temporelle intra-journée).
    group_start = 0
    while group_start < len(samples):
        kickoff = samples[group_start]["kickoff"]
        group_end = group_start + 1
        while (group_end < len(samples)
               and samples[group_end]["kickoff"] == kickoff):
            group_end += 1
        if group_start >= cut:
            train = [row for row in samples if row["kickoff"] < kickoff]
            train_counts = Counter(row["outcome"] for row in train)
            if not any(train_counts[label] == 0 for label in CLASSES):
                model = make_model()
                model.fit([row["features"] for row in train],
                          [row["outcome"] for row in train])
                current_group = samples[group_start:group_end]
                vectors = model.predict_proba(
                    [row["features"] for row in current_group]
                )
                for current, vector in zip(current_group, vectors):
                    probs = {label: 0.0 for label in CLASSES}
                    for label, value in zip(model.classes_, vector):
                        probs[label] = float(value)
                    probs = validate_probability_map(probs)
                    predictions.append({
                        "match_id": current["match_id"],
                        "outcome": current["outcome"], "probs": probs,
                        "kickoff": current["kickoff"], "train_n": len(train)
                    })
                evaluation_groups.append({
                    "kickoff": kickoff.isoformat(),
                    "train_n": len(train),
                    "test_group_n": len(current_group),
                    "match_ids": [row["match_id"] for row in current_group]
                })
        group_start = group_end

    result["initial_train_n"] = cut
    result["walk_forward_groups_n"] = len(evaluation_groups)
    result["walk_forward_groups"] = evaluation_groups
    result["walk_forward_predictions_n"] = len(predictions)
    if len(predictions) < 5:
        result["status"] = "INSUFFICIENT_WALK_FORWARD_PREDICTIONS"
        return result

    result["cross_validation"] = score_metrics(predictions)
    market_by_id = {str(row["match_id"]): row for row in market_rows}
    paired_model, paired_market = [], []
    for prediction in predictions:
        market = market_by_id.get(prediction["match_id"])
        if market:
            paired_model.append(prediction)
            paired_market.append({"outcome": market["outcome"],
                                  "probs": market["probs"]})
    result["comparison_n"] = len(paired_model)
    result["model_paired"] = score_metrics(paired_model) if paired_model else None
    result["market_paired"] = score_metrics(paired_market) if paired_market else None
    if paired_model:
        result["better_log_loss_than_market"] = (
            result["model_paired"]["log_loss"] < result["market_paired"]["log_loss"])
        result["better_brier_than_market"] = (
            result["model_paired"]["brier_score"] < result["market_paired"]["brier_score"])
    result["status"] = "TEAM_FORM_WALK_FORWARD_EXPERIMENT_COMPLETED"
    result["calibration_status"] = "DESCRIPTIVE_ECE_ONLY_NOT_CALIBRATED"
    result["feature_set"] = "per_team_8_features_overall_plus_home_away_venue_form_last_5"
    result["team_name_matching"] = "curated_aliases_with_squad_separation"
    return result

def latest_complete_1x2_snapshot(odds_rows, match_name, cutoff):
    """Dernier snapshot Betclic 1X2 complet avant cutoff, marge retiree."""
    home, away = split_teams_norm(match_name)
    if not home or not away:
        return None
    snapshots = defaultdict(dict)
    for selection, price, collected_at in odds_rows:
        stamp = parse_utc(collected_at)
        if stamp is None or stamp > cutoff or price is None or float(price) <= 1:
            continue
        outcome = classify_selection(selection, home, away)
        if outcome is not None:
            snapshots[stamp][outcome] = float(price)
    complete = []
    for stamp, prices in snapshots.items():
        probabilities = fair_probs(prices)
        if probabilities:
            complete.append((stamp, prices, probabilities))
    if not complete:
        return None
    return max(complete, key=lambda row: row[0])



def market_comparison_status(model_probs, market_probs, threshold=0.15):
    """Classe les grands ecarts comme anomalies a examiner, jamais comme value bets."""
    if not market_probs:
        return "NO_MARKET"
    max_gap = max(abs(float(model_probs[label]) - float(market_probs[label]))
                  for label in CLASSES)
    return "REVIEW_LARGE_DIVERGENCE" if max_gap >= threshold else "NO_LARGE_DIVERGENCE"

def prediction_action_status(history_quality, comparison_status, model_status):
    """Bloque toute recommandation tant que le modele n'est pas valide."""
    if history_quality != "STANDARD_3_PLUS":
        return "NO_BET_LOW_HISTORY"
    if comparison_status == "REVIEW_LARGE_DIVERGENCE":
        return "NO_BET_LARGE_DIVERGENCE"
    if model_status != "VALIDATED":
        return "NO_BET_MODEL_UNVALIDATED"
    return "ELIGIBLE_FOR_REVIEW_ONLY"


UPCOMING_HISTORY_GAPS_PATH = Path("reports/upcoming_team_history_gaps.csv")
UPCOMING_HISTORY_GAP_FIELDS = [
    "match_id", "match_name", "kickoff_utc", "home_team", "away_team",
    "home_prior_matches", "away_prior_matches", "home_team_key", "away_team_key",
    "missing_history_teams", "home_similar_history_keys", "away_similar_history_keys", "diagnostic",
]


def similar_prior_history_keys(team, kickoff, history, limit=3, minimum_similarity=0.55):
    """Liste des clés fournisseur proches pour examen humain seulement; aucun alias automatique."""
    target = team_key(team)
    target_name, target_profile = target.rsplit("|", 1)
    candidates = set()
    for row in history:
        if row.get("date") is None or row["date"] >= kickoff:
            continue
        for key in (row.get("home"), row.get("away")):
            if not key or key == target:
                continue
            name, profile = key.rsplit("|", 1)
            if profile == target_profile:
                candidates.add(name)
    scored = []
    for name in candidates:
        score = SequenceMatcher(None, target_name, name).ratio()
        if score >= minimum_similarity:
            scored.append((score, name + "|" + target_profile))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return " || ".join(f"{key}:{score:.2f}" for score, key in scored[:limit])


def history_gap_record(match_id, match_name, kickoff, home, away, home_n, away_n, history=None):
    """Expose les équipes sans historique fournisseur; n'effectue aucun rapprochement flou."""
    missing = []
    if int(home_n) == 0:
        missing.append("HOME:" + str(home))
    if int(away_n) == 0:
        missing.append("AWAY:" + str(away))
    if not missing:
        return None
    return {
        "match_id": str(match_id),
        "match_name": str(match_name or ""),
        "kickoff_utc": kickoff.isoformat() if kickoff else "",
        "home_team": str(home or ""),
        "away_team": str(away or ""),
        "home_prior_matches": int(home_n),
        "away_prior_matches": int(away_n),
        "home_team_key": team_key(home) if home else "",
        "away_team_key": team_key(away) if away else "",
        "missing_history_teams": ";".join(missing),
        "home_similar_history_keys": similar_prior_history_keys(home, kickoff, history or []) if home and kickoff else "",
        "away_similar_history_keys": similar_prior_history_keys(away, kickoff, history or []) if away and kickoff else "",
        "diagnostic": "NO_PRIOR_PROVIDER_HISTORY_EXACT_CANONICAL_KEY",
    }


def build_upcoming_dataset(db_path=DB_PATH):
    path = Path(db_path)
    now = datetime.now(timezone.utc)
    with sqlite3.connect(f"file:{path.resolve()}?mode=ro", uri=True) as conn:
        history = load_history(conn)
        # Les anciennes bases Betclic ne possedent pas toutes la colonne
        # competition_name. Detecter le schema evite de bloquer toute prediction.
        match_columns = {
            row[1] for row in conn.execute("PRAGMA table_info(matches)").fetchall()
        }
        competition_expr = "competition_name" if "competition_name" in match_columns else "NULL"
        fixtures = conn.execute(f"""
            SELECT match_id, match_name, match_date, {competition_expr}
            FROM matches
            WHERE sport='football' AND COALESCE(is_live, 0)=0
        """).fetchall()
        odds_by_match = defaultdict(list)
        fixture_ids = [str(row[0]) for row in fixtures]
        if fixture_ids:
            placeholders = ",".join("?" for _ in fixture_ids)
            odds_rows = conn.execute(f"""
                SELECT match_id, selection_name, odds, collected_at
                FROM odds_history
                WHERE match_id IN ({placeholders})
                  AND market_name=? AND suspended=0 AND odds>1
                ORDER BY collected_at, id
            """, (*fixture_ids, MARKET)).fetchall()
            for mid, selection, price, collected_at in odds_rows:
                odds_by_match[str(mid)].append((selection, price, collected_at))
    upcoming, rejected = [], defaultdict(int)
    history_gaps = []
    for match_id, name, match_date, competition_name in fixtures:
        kickoff = parse_utc(match_date)
        if kickoff is None:
            rejected["invalid_date"] += 1
            continue
        if kickoff <= now:
            continue
        home, away = split_teams(name)
        if not home or not away:
            rejected["invalid_fixture"] += 1
            continue
        # Strict threshold (3 matches) remains mandatory for training and backtesting.
        # Upcoming fallback >=1 is explicitly marked as low-history experimental.
        home_n = team_prior_match_count(history, home, kickoff)
        away_n = team_prior_match_count(history, away, kickoff)
        hf = team_form(history, home, kickoff, minimum_matches=1)
        af = team_form(history, away, kickoff, minimum_matches=1)
        if hf is None or af is None:
            gap = history_gap_record(
                match_id, name, kickoff, home, away, home_n, away_n, history=history
            )
            if gap is not None:
                history_gaps.append(gap)
            rejected["no_prior_match_even_with_fallback"] += 1
            continue
        home_last5 = team_last_five_details(history, home, kickoff)
        away_last5 = team_last_five_details(history, away, kickoff)
        match_odds = odds_by_match.get(str(match_id), [])
        market = latest_complete_1x2_snapshot(match_odds, name, now)
        market_movement = summarize_1x2_movement(match_odds, name, now)
        is_today_local = kickoff.astimezone(PREMATCH_TIMEZONE).date() == now.astimezone(PREMATCH_TIMEZONE).date()
        movements = market_movement.get(
            "max_step_odds_change_pct", market_movement.get("odds_change_pct", {})
        )
        if is_today_local:
            # Recherche limitee aux matchs du jour pour preserver la duree du pipeline.
            web_research = research_match_news(name, movements, timeout=5, force=True)
        elif market_movement.get("status") == "MOVEMENT_MEASURED":
            web_research = research_match_news(name, movements, timeout=5)
        else:
            web_research = {
                "status": "NOT_TRIGGERED", "triggered_moves": {},
                "checked_at_utc": datetime.now(timezone.utc).isoformat(), "items": []
            }
        upcoming.append({"match_id": str(match_id), "match_name": name,
                         "competition_name": competition_name or "Championnat non renseigné",
"kickoff": kickoff, "features": (team_form_features(history, home, kickoff, "HOME", minimum_matches=1) + team_form_features(history, away, kickoff, "AWAY", minimum_matches=1)),
                         "form_matches_home": home_n, "form_matches_away": away_n,
                         "form_last5_home": home_last5, "form_last5_away": away_last5,
                         "history_quality": "STANDARD_3_PLUS" if min(home_n, away_n) >= MIN_PRIOR_MATCHES
                                            else "LOW_HISTORY_EXPERIMENTAL",
                         "market_snapshot": market,
                         "market_movement": market_movement,
                         "web_research": web_research})
    upcoming.sort(key=lambda r: r["kickoff"])
    UPCOMING_HISTORY_GAPS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with UPCOMING_HISTORY_GAPS_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=UPCOMING_HISTORY_GAP_FIELDS)
        writer.writeheader()
        writer.writerows(history_gaps)
    print("FIXTURES FUTURES SANS HISTORIQUE FOURNISSEUR :", len(history_gaps))
    print("DIAGNOSTIC DES ECARTS D'HISTORIQUE :", UPCOMING_HISTORY_GAPS_PATH)
    return upcoming, dict(rejected)


def fit_final_model(samples):
    """Entrainement final autorise a partir de 80 matchs distincts et des trois classes."""
    counts = Counter(r["outcome"] for r in samples)
    if len(samples) < MIN_TRAINING_MATCHES or any(counts[c] < 1 for c in CLASSES):
        return None
    model = make_model()
    model.fit([r["features"] for r in samples], [r["outcome"] for r in samples])
    return model


def split_team_keys(match_name):
    home, away = split_teams(match_name)
    return team_key(home), team_key(away)


def load_history_from_db(db_path):
    with sqlite3.connect(f"file:{Path(db_path).resolve()}?mode=ro", uri=True) as conn:
        return load_history(conn)


def train_and_predict(samples, db_path=DB_PATH, evaluation_status=None):
    model = fit_final_model(samples)
    if model is None:
        print(f"ENTRAINEMENT FINAL NON EXECUTE : {MIN_TRAINING_MATCHES} matchs distincts minimum requis et une observation par classe.")
        return False
    counts = Counter(r["outcome"] for r in samples)
    pilot_status = ("EXPERIMENTAL_SINGLETON_CLASS_NO_CV"
                    if any(counts[c] < MIN_CLASS_COUNT_FOR_LOO for c in CLASSES)
                    else "EXPERIMENTAL_NOT_VALIDATED")
    print("ENTRAINEMENT PILOTE : utilise les", len(samples), "matchs admissibles.")
    print("Couverture des classes :", dict(counts))
    print("Validation croisee :", evaluation_status or "non executee")
    print("Statut du modele :", pilot_status)
    # Les résultats confirmés restent dans la base privée restaurée par le workflow.
    # L'archive publique est volontairement purgée de tout résultat et ne peut donc
    # pas servir de source d'apprentissage supervisé.
    # Migrer le schéma privé avant lecture : le feedback est exécuté avant
    # prediction_history.py dans le workflow, qui faisait auparavant cette migration.
    feedback_db = Path(db_path)
    with sqlite3.connect(feedback_db) as conn:
        ensure_prediction_history_schema(conn)
    feedback = load_and_fit(feedback_db)
    previous_calibrator = load_validated_calibrator()
    active_feedback = feedback if feedback.get("model") is not None else previous_calibrator
    active_feedback_status = (active_feedback or {}).get("status", {}).get("status", feedback["status"]["status"])
    active_feedback_created_at = (active_feedback or {}).get("created_at_utc", "")

    # Le calibrateur joint modele/marche a priorite; il remplace le calibrateur
    # modele-seul afin d'eviter d'appliquer deux corrections incompatibles.
    divergence_feedback = load_and_fit_market_divergence(feedback_db)
    previous_divergence = load_validated_market_calibrator()
    active_divergence = (divergence_feedback if divergence_feedback.get("model") is not None
                         else previous_divergence)
    active_divergence_status = (active_divergence or {}).get("status", {}).get(
        "status", divergence_feedback["status"]["status"])
    active_divergence_created_at = (active_divergence or {}).get("created_at_utc", "")
    active_divergence_history_n = (active_divergence or {}).get("status", {}).get(
        "history_n", divergence_feedback["status"].get("history_n", 0))
    upcoming, rejected = build_upcoming_dataset(db_path)
    history_for_goals = load_history_from_db(db_path)
    predictions = []
    if upcoming:
        vectors = model.predict_proba([r["features"] for r in upcoming])
        for row, vector in zip(upcoming, vectors):
            probs = {c: 0.0 for c in CLASSES}
            for label, p in zip(model.classes_, vector):
                probs[label] = float(p)
            raw_probs = validate_probability_map(probs)
            market_probs = row["market_snapshot"][2] if row.get("market_snapshot") else None
            if active_divergence and active_divergence.get("model") is not None and market_probs:
                probs = apply_market_calibrator(raw_probs, market_probs, active_divergence)
            else:
                probs = apply_calibrator(raw_probs, active_feedback)
            probs = validate_probability_map(probs)
            goal_probs = predict_goal_markets(history_for_goals, *split_team_keys(row["match_name"]), row["kickoff"])
            predictions.append({**row, "raw_probs": raw_probs, "probs": probs,
                                "prediction": max(probs, key=probs.get),
                                "goal_markets": goal_probs})
    # Timestamp after all probabilities and post-processing exist: conservative upper bound.
    prediction_generated_at = datetime.now(timezone.utc).isoformat()
    PREDICTIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with PREDICTIONS_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "match_id", "competition_name", "match_name", "generated_at_utc", "kickoff_utc", "prediction",
            "prob_home", "prob_draw", "prob_away",
            "model_raw_prob_home", "model_raw_prob_draw", "model_raw_prob_away",
            "model_status",
            "feedback_status", "feedback_calibrator_created_at_utc", "feedback_history_n",
            "market_divergence_status", "market_divergence_calibrator_created_at_utc",
            "market_divergence_history_n",
            "form_matches_home", "form_matches_away", "history_quality",
            "market_status", "market_snapshot_utc", "market_prob_home",
            "market_prob_draw", "market_prob_away", "edge_home_pp",
            "edge_draw_pp", "edge_away_pp", "max_abs_edge_pp", "comparison_status", "action_status", "goal_model_status", "lambda_home", "lambda_away", "goal_history_home_n", "goal_history_away_n", "over_1_5", "under_1_5", "over_2_5", "under_2_5", "over_3_5", "under_3_5", "btts_yes", "btts_no", "market_movement_status", "market_movement_pattern", "movement_cause_status", "movement_snapshots_n", "movement_opening_at", "movement_latest_at", "movement_delta_home_pp", "movement_delta_draw_pp", "movement_delta_away_pp", "web_research_status", "web_research_triggered_moves", "web_research_checked_at_utc", "web_research_findings_json"])
        writer.writeheader()
        for row in predictions:
            writer.writerow({
                "match_id": row["match_id"],
                "competition_name": row.get("competition_name", "Championnat non renseigné"),
                "match_name": row["match_name"],
                "generated_at_utc": prediction_generated_at,
                "kickoff_utc": row["kickoff"].isoformat(),
                "prediction": row["prediction"],
                "prob_home": round(row["probs"]["HOME"], 6),
                "prob_draw": round(row["probs"]["DRAW"], 6),
                "prob_away": round(row["probs"]["AWAY"], 6),
                "model_raw_prob_home": round(row["raw_probs"]["HOME"], 6),
                "model_raw_prob_draw": round(row["raw_probs"]["DRAW"], 6),
                "model_raw_prob_away": round(row["raw_probs"]["AWAY"], 6),
                "model_status": pilot_status,
                "feedback_status": active_feedback_status,
                "feedback_calibrator_created_at_utc": active_feedback_created_at,
                "feedback_history_n": feedback["status"]["history_n"],
                "market_divergence_status": active_divergence_status,
                "market_divergence_calibrator_created_at_utc": active_divergence_created_at,
                "market_divergence_history_n": active_divergence_history_n,
                "form_matches_home": row["form_matches_home"],
                "form_matches_away": row["form_matches_away"],
                "history_quality": row["history_quality"],
                "market_status": "AVAILABLE" if row.get("market_snapshot") else "NO_COMPLETE_PREMATCH_1X2",
                "market_snapshot_utc": row["market_snapshot"][0].isoformat()
                    if row.get("market_snapshot") else "",
                "market_prob_home": round(row["market_snapshot"][2]["HOME"], 6)
                    if row.get("market_snapshot") else "",
                "market_prob_draw": round(row["market_snapshot"][2]["DRAW"], 6)
                    if row.get("market_snapshot") else "",
                "market_prob_away": round(row["market_snapshot"][2]["AWAY"], 6)
                    if row.get("market_snapshot") else "",
                "edge_home_pp": round((row["probs"]["HOME"] - row["market_snapshot"][2]["HOME"]) * 100, 2)
                    if row.get("market_snapshot") else "",
                "edge_draw_pp": round((row["probs"]["DRAW"] - row["market_snapshot"][2]["DRAW"]) * 100, 2)
                    if row.get("market_snapshot") else "",
                "edge_away_pp": round((row["probs"]["AWAY"] - row["market_snapshot"][2]["AWAY"]) * 100, 2)
                    if row.get("market_snapshot") else "",
                "max_abs_edge_pp": round(max(abs(row["probs"][c] - row["market_snapshot"][2][c])
                    for c in CLASSES) * 100, 2) if row.get("market_snapshot") else "",
                "comparison_status": market_comparison_status(
                    row["probs"], row["market_snapshot"][2] if row.get("market_snapshot") else None),
                "action_status": prediction_action_status(
                    row["history_quality"],
                    market_comparison_status(row["probs"],
                        row["market_snapshot"][2] if row.get("market_snapshot") else None),
                    pilot_status),
                "goal_model_status": row["goal_markets"].get("status"),
                "lambda_home": round(row["goal_markets"]["lambda_home"], 4) if "lambda_home" in row["goal_markets"] else "",
                "lambda_away": round(row["goal_markets"]["lambda_away"], 4) if "lambda_away" in row["goal_markets"] else "",
                "goal_history_home_n": row["goal_markets"].get("home_history_n", ""),
                "goal_history_away_n": row["goal_markets"].get("away_history_n", ""),
                "over_1_5": round(row["goal_markets"]["OVER_1_5"], 6) if "OVER_1_5" in row["goal_markets"] else "",
                "under_1_5": round(row["goal_markets"]["UNDER_1_5"], 6) if "UNDER_1_5" in row["goal_markets"] else "",
                "over_2_5": round(row["goal_markets"]["OVER_2_5"], 6) if "OVER_2_5" in row["goal_markets"] else "",
                "under_2_5": round(row["goal_markets"]["UNDER_2_5"], 6) if "UNDER_2_5" in row["goal_markets"] else "",
                "over_3_5": round(row["goal_markets"]["OVER_3_5"], 6) if "OVER_3_5" in row["goal_markets"] else "",
                "under_3_5": round(row["goal_markets"]["UNDER_3_5"], 6) if "UNDER_3_5" in row["goal_markets"] else "",
                "btts_yes": round(row["goal_markets"]["BTTS_YES"], 6) if "BTTS_YES" in row["goal_markets"] else "",
                "btts_no": round(row["goal_markets"]["BTTS_NO"], 6) if "BTTS_NO" in row["goal_markets"] else "",
                "market_movement_status": row["market_movement"]["status"],
                "market_movement_pattern": row["market_movement"].get("pattern", ""),
                "movement_cause_status": row["market_movement"]["cause_status"],
                "movement_snapshots_n": row["market_movement"].get("snapshots_n", ""),
                "movement_opening_at": row["market_movement"].get("opening_at", ""),
                "movement_latest_at": row["market_movement"].get("latest_at", ""),
                "movement_delta_home_pp": round(row["market_movement"]["probability_delta_pp"]["HOME"], 3) if "probability_delta_pp" in row["market_movement"] else "",
                "movement_delta_draw_pp": round(row["market_movement"]["probability_delta_pp"]["DRAW"], 3) if "probability_delta_pp" in row["market_movement"] else "",
                "movement_delta_away_pp": round(row["market_movement"]["probability_delta_pp"]["AWAY"], 3) if "probability_delta_pp" in row["market_movement"] else "",
                "web_research_status": row["web_research"].get("status", ""),
                "web_research_triggered_moves": json.dumps(row["web_research"].get("triggered_moves", {}), ensure_ascii=False),
                "web_research_checked_at_utc": row["web_research"].get("checked_at_utc", ""),
                "web_research_findings_json": json.dumps(row["web_research"].get("items", []), ensure_ascii=False)})
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "classes": list(model.classes_),
                 "feature_definition": "16 total: per team overall_form[points,gf,ga,gd] + relevant_venue_form[points,gf,ga,gd]; venue_form falls back to overall when fewer than 2 venue matches",
                  "calibration_status": "DESCRIPTIVE_ECE_ONLY_NOT_CALIBRATED",
                 "feedback_learning": feedback["status"],
                 "active_feedback_status": active_feedback_status,
                 "feedback_calibrator_created_at_utc": active_feedback_created_at,
                 "market_divergence_status": active_divergence_status,
                 "market_divergence_calibrator_created_at_utc": active_divergence_created_at,
                 "market_divergence_history_n": active_divergence_history_n,
                 "training_n": len(samples),
                 "trained_at_utc": datetime.now(timezone.utc).isoformat(),
                 "class_counts": dict(counts),
                 "sklearn_version": sklearn.__version__,
                 "joblib_version": joblib.__version__,
                 "validation_status": evaluation_status or "NOT_EVALUATED",
                 "status": pilot_status}, MODEL_PATH)
    print("Matchs futurs avec historique suffisant :", len(upcoming))
    print("Matchs futurs exclus :", rejected)
    print("Predictions generees :", len(predictions))
    print("Correction par historique :", feedback["status"]["status"])
    print("CSV predictions :", PREDICTIONS_PATH)
    print("Modele entraine sur l'ensemble admissible :", MODEL_PATH)
    return True


def public_evaluation_summary(result):
    """Remove private fixture identifiers from public workflow log output."""
    summary = dict(result)
    groups = summary.get("walk_forward_groups", [])
    if isinstance(groups, list):
        summary["walk_forward_groups"] = [
            {key: value for key, value in group.items() if key != "match_ids"}
            if isinstance(group, dict) else group
            for group in groups
        ]
    return summary


def main():
    samples, rejected = build_team_dataset()
    market_rows, market_diag = build_dataset()
    print("=== MODELE FORME DES EQUIPES - PILOTE SUR TOUT L'ECHANTILLON ===")
    print("Echantillons admissibles :", len(samples))
    source_counts = Counter(source for row in samples for source in row.get("result_sources", []))
    print("Sources des resultats admissibles :", dict(sorted(source_counts.items())))
    print("Rejets agreges :", rejected)
    print("Diagnostic marche :", market_diag)
    result = evaluate(samples, market_rows)
    oof_market_rows, oof_market_diag = build_oof_market_rows(samples)
    print("Diagnostic marche OOF direct par ID Betclic :", oof_market_diag)
    calibration_oof = build_calibration_oof_predictions(samples, oof_market_rows)
    write_calibration_oof_predictions(calibration_oof)
    result["calibration_oof_predictions_n"] = len(calibration_oof)
    result["calibration_oof_source"] = "TEAM_FORM_EXPANDING_WINDOW_OOF"
    print("TEAM_FORM_CALIBRATION_OOF_SUMMARY :", {
        "predictions": len(calibration_oof),
        "minimum_base_train_n": min((r["base_train_n"] for r in calibration_oof), default=0),
        "source": "TEAM_FORM_EXPANDING_WINDOW_OOF",
        "status": "READY_FOR_FEEDBACK_EVALUATION" if len(calibration_oof) >= 80 else "INSUFFICIENT_OOF_HISTORY",
    })
    print("Evaluation :", public_evaluation_summary(result))
    # L'entrainement final utilise tous les labels disponibles des trois classes.
    # La validation walk-forward est distincte du statut de maturite production.
    trained = train_and_predict(samples, evaluation_status=result["status"])
    if trained and result["status"] == "TEAM_FORM_WALK_FORWARD_EXPERIMENT_COMPLETED":
        final_status = "PILOT_TRAINED_EXPERIMENTAL_WALK_FORWARD_COMPLETED"
    elif trained:
        final_status = "PILOT_TRAINED_EXPERIMENTAL_VALIDATION_INSUFFICIENT"
    else:
        final_status = result["status"]
    print("Les predictions sont experimentales et non validees.")
    print("STATUT EVALUATION :", result["status"])
    print("STATUT FINAL PILOTE :", final_status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
