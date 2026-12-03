"""Apprentissage controle de la divergence entre probabilites du modele et marche Betclic.

Le calibrateur apprend conjointement a partir des probabilites brutes du modele
et des probabilites Betclic sans marge. Il n'est promu qu'apres holdout
chronologique ET validation walk-forward, en battant le modele brut et le marche.
"""
import csv
import hashlib
import csv
import hashlib
import math
import os
import sqlite3
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import joblib
from sklearn.linear_model import LogisticRegression

CLASSES = ("HOME", "DRAW", "AWAY")
DB_PATH = Path("data/betclic_history.db")
MODEL_PATH = Path("artifacts/market_divergence_calibrator.joblib")
STATUS_PATH = Path("reports/market_divergence_learning_status.json")
OOF_PATH = Path("reports/team_form_oof_predictions.csv")
MIN_HISTORY = 80
MIN_TRAIN = 50
MIN_HOLDOUT = 20
MIN_BRIER_GAIN = 0.002
MIN_LOGLOSS_GAIN = 0.005
SCHEMA_VERSION = 1
MAX_MARKET_AGE_MINUTES = 120


def parse_time(value):
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except (TypeError, ValueError, OverflowError):
        return None


def valid_probs(values):
    try:
        probs = [float(values[k]) for k in CLASSES]
    except (TypeError, ValueError, KeyError, OverflowError):
        return None
    if any(not math.isfinite(p) or p <= 0 or p > 1 for p in probs):
        return None
    total = sum(probs)
    if abs(total - 1.0) > 0.002:
        return None
    return [p / total for p in probs]


def feature_vector(model_probs, market_probs):
    """Features strictement disponibles avant le coup d'envoi."""
    model = valid_probs(dict(zip(CLASSES, model_probs))) if not isinstance(model_probs, dict) else valid_probs(model_probs)
    market = valid_probs(dict(zip(CLASSES, market_probs))) if not isinstance(market_probs, dict) else valid_probs(market_probs)
    if model is None or market is None:
        raise ValueError("Probabilites modele/marche invalides.")
    return [math.log(max(1e-6, p)) for p in model + market]


def metrics(rows, predictions):
    n = len(rows)
    if not n:
        return None
    brier = 0.0
    logloss = 0.0
    for row, probs in zip(rows, predictions):
        idx = CLASSES.index(row["outcome"])
        brier += sum((probs[i] - float(i == idx)) ** 2 for i in range(3))
        logloss -= math.log(max(1e-15, probs[idx]))
    return {"n": n, "brier": brier / n, "logloss": logloss / n}


def _model_predictions(model, rows):
    index = {label: i for i, label in enumerate(model.classes_)}
    matrix = [feature_vector(r["model_probs"], r["market_probs"]) for r in rows]
    return [[float(p[index[label]]) for label in CLASSES]
            for p in model.predict_proba(matrix)]


def load_completed_market_forecasts(db_path=DB_PATH):
    """Une observation par match, strictement pré-match, avec résultat confirmé."""
    path = Path(db_path)
    if not path.is_file():
        return []
    with sqlite3.connect(f"file:{path.resolve()}?mode=ro", uri=True) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only=ON")
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "prediction_history" not in tables:
            return []
        cols = {r[1] for r in conn.execute("PRAGMA table_info(prediction_history)")}
        required = {"match_id", "generated_at_utc", "kickoff_utc", "market_snapshot_utc",
                    "market_prob_home", "market_prob_draw", "market_prob_away",
                    "model_raw_prob_home", "model_raw_prob_draw", "model_raw_prob_away",
                    "actual_outcome", "actual_home_score", "actual_away_score", "market_status"}
        if not required.issubset(cols):
            return []
        rows = [dict(r) for r in conn.execute("""
            SELECT match_id, generated_at_utc, kickoff_utc, market_snapshot_utc,
                   model_raw_prob_home, model_raw_prob_draw, model_raw_prob_away,
                   market_prob_home, market_prob_draw, market_prob_away,
                   actual_outcome, actual_home_score, actual_away_score
            FROM prediction_history
            WHERE actual_outcome IS NOT NULL
              AND actual_home_score IS NOT NULL AND actual_away_score IS NOT NULL
              AND market_status='AVAILABLE'
        """)]
    grouped = {}
    conflicts = set()
    for row in rows:
        if row["actual_outcome"] not in CLASSES:
            continue
        kickoff = parse_time(row["kickoff_utc"])
        generated = parse_time(row["generated_at_utc"])
        market_at = parse_time(row["market_snapshot_utc"])
        if not kickoff or not generated or not market_at:
            continue
        if not (market_at <= generated < kickoff):
            continue
        # N utiliser que le snapshot Betclic frais réellement admissible au moment
        # de la prediction; les anciens snapshots ne doivent pas apprendre le signal.
        if (generated - market_at).total_seconds() > MAX_MARKET_AGE_MINUTES * 60:
            continue
        try:
            hs, aws = int(row["actual_home_score"]), int(row["actual_away_score"])
        except (TypeError, ValueError, OverflowError):
            continue
        derived = "HOME" if hs > aws else "AWAY" if hs < aws else "DRAW"
        if derived != row["actual_outcome"]:
            continue
        model = valid_probs({
            "HOME": row["model_raw_prob_home"], "DRAW": row["model_raw_prob_draw"],
            "AWAY": row["model_raw_prob_away"]})
        market = valid_probs({
            "HOME": row["market_prob_home"], "DRAW": row["market_prob_draw"],
            "AWAY": row["market_prob_away"]})
        if model is None or market is None:
            continue
        key = str(row["match_id"])
        item = {"match_id": key, "kickoff": kickoff, "generated": generated,
                "outcome": derived, "model_probs": model, "market_probs": market}
        if key in grouped and grouped[key]["outcome"] != derived:
            conflicts.add(key)
        elif key not in grouped or generated > grouped[key]["generated"]:
            grouped[key] = item
    for key in conflicts:
        grouped.pop(key, None)
    archived = sorted(grouped.values(), key=lambda r: (r["kickoff"], r["match_id"]))
    oof = load_walk_forward_market_forecasts()
    archived_keys = {hashlib.sha256(str(r["match_id"]).encode("utf-8")).hexdigest()[:24] for r in archived}
    merged = archived + [r for r in oof if str(r["match_id"]) not in archived_keys]
    return sorted(merged, key=lambda r: (r["kickoff"], r["match_id"]))


def load_walk_forward_market_forecasts(csv_path=Path("reports/team_form_oof_predictions.csv")):
    """OOF pre-match forecasts paired with the last complete Betclic snapshot before kickoff.

    The market snapshot timestamp is the effective forecast timestamp: the OOF
    model used only earlier results and the market quote existed at that time.
    """
    path = Path(csv_path)
    if not path.is_file():
        return []
    grouped = {}
    conflicts = set()
    with path.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            if row.get("source") != "TEAM_FORM_EXPANDING_WINDOW_OOF":
                continue
            try:
                if int(row.get("base_train_n") or 0) < 80:
                    continue
            except (TypeError, ValueError, OverflowError):
                continue
            key = (row.get("match_key_hash") or "").strip()
            kickoff = parse_time(row.get("kickoff_utc"))
            market_at = parse_time(row.get("market_snapshot_utc"))
            if not key or not kickoff or not market_at or market_at >= kickoff:
                continue
            model = valid_probs({"HOME": row.get("prob_home"),
                                 "DRAW": row.get("prob_draw"),
                                 "AWAY": row.get("prob_away")})
            market = valid_probs({"HOME": row.get("market_prob_home"),
                                  "DRAW": row.get("market_prob_draw"),
                                  "AWAY": row.get("market_prob_away")})
            if model is None or market is None or row.get("outcome") not in CLASSES:
                continue
            item = {"match_id": key, "kickoff": kickoff, "generated": market_at,
                    "outcome": row["outcome"], "model_probs": model,
                    "market_probs": market}
            if key in grouped and (grouped[key]["outcome"] != item["outcome"]
                    or grouped[key]["kickoff"].date() != item["kickoff"].date()
                    or grouped[key]["model_probs"] != item["model_probs"]
                    or grouped[key]["market_probs"] != item["market_probs"]):
                conflicts.add(key)
            else:
                grouped[key] = item
    for key in conflicts:
        grouped.pop(key, None)
    return sorted(grouped.values(), key=lambda r: (r["kickoff"], r["match_id"]))


def combine_archived_and_oof_market_forecasts(archived, oof):
    """Deduplicate OOF hashes against canonical Betclic IDs; exclude conflicts."""
    archive_hash = {
        hashlib.sha256(str(row["match_id"]).encode("utf-8")).hexdigest()[:24]: row
        for row in archived
    }
    oof_by_hash = {str(row["match_id"]): row for row in oof}
    overlap = set(archive_hash) & set(oof_by_hash)
    conflicts = set()
    for key in overlap:
        a, b = archive_hash[key], oof_by_hash[key]
        if a["kickoff"].date() != b["kickoff"].date() or a["outcome"] != b["outcome"]:
            conflicts.add(key)
    combined = [row for key, row in archive_hash.items() if key not in conflicts]
    combined.extend(row for key, row in oof_by_hash.items()
                    if key not in overlap and key not in conflicts)
    combined.sort(key=lambda r: (r["kickoff"], r["match_id"]))
    return combined, {"archived_market_n": len(archived), "oof_market_n": len(oof),
                      "overlap_deduplicated_n": len(overlap - conflicts),
                      "conflicting_same_id_excluded_n": len(conflicts),
                      "combined_unique_n": len(combined)}

def load_walk_forward_market_forecasts(csv_path=OOF_PATH):
    """Load walk-forward OOF rows paired with a timestamped Betclic market snapshot."""
    path = Path(csv_path)
    if not path.is_file():
        return []
    grouped = {}
    conflicts = set()
    with path.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            if row.get("source") != "TEAM_FORM_EXPANDING_WINDOW_OOF":
                continue
            try:
                if int(row.get("base_train_n") or 0) < 80:
                    continue
            except (TypeError, ValueError, OverflowError):
                continue
            kickoff = parse_time(row.get("kickoff_utc"))
            market_at = parse_time(row.get("market_snapshot_utc"))
            if kickoff is None or market_at is None or market_at >= kickoff:
                continue
            model = valid_probs({"HOME": row.get("prob_home"), "DRAW": row.get("prob_draw"), "AWAY": row.get("prob_away")})
            market = valid_probs({"HOME": row.get("market_prob_home"), "DRAW": row.get("market_prob_draw"), "AWAY": row.get("market_prob_away")})
            outcome = row.get("outcome")
            key = (row.get("match_key_hash") or "").strip()
            if not key or outcome not in CLASSES or model is None or market is None:
                continue
            item = {"match_id": key, "kickoff": kickoff, "generated": market_at, "outcome": outcome, "model_probs": model, "market_probs": market, "source": "WALK_FORWARD_OOF"}
            if key in grouped and (grouped[key]["outcome"] != item["outcome"] or grouped[key]["kickoff"] != item["kickoff"] or grouped[key]["model_probs"] != item["model_probs"] or grouped[key]["market_probs"] != item["market_probs"]):
                conflicts.add(key)
            else:
                grouped[key] = item
    for key in conflicts:
        grouped.pop(key, None)
    return sorted(grouped.values(), key=lambda r: (r["kickoff"], r["match_id"]))

def _split(rows):
    ordered = sorted(rows, key=lambda r: (r["kickoff"], r["match_id"]))
    if len(ordered) < MIN_TRAIN + MIN_HOLDOUT:
        return [], []
    cut = max(MIN_TRAIN, min(len(ordered) - MIN_HOLDOUT, int(len(ordered) * .75)))
    while cut < len(ordered) and ordered[cut]["kickoff"] == ordered[cut - 1]["kickoff"]:
        cut += 1
    if len(ordered) - cut < MIN_HOLDOUT:
        cut = len(ordered) - MIN_HOLDOUT
        while cut > 0 and ordered[cut]["kickoff"] == ordered[cut - 1]["kickoff"]:
            cut -= 1
    train, holdout = ordered[:cut], ordered[cut:]
    return (train, holdout) if len(train) >= MIN_TRAIN and len(holdout) >= MIN_HOLDOUT else ([], [])


def rolling_evaluation(rows, initial_train_n=50, batch_size=5):
    ordered = sorted(rows, key=lambda r: (r["kickoff"], r["match_id"]))
    if len(ordered) <= initial_train_n:
        return {"status": "INSUFFICIENT_ROWS", "test_n": 0, "folds_n": 0}
    cursor = initial_train_n
    while cursor < len(ordered) and ordered[cursor]["kickoff"] == ordered[cursor - 1]["kickoff"]:
        cursor += 1
    train, evaluated, folds = list(ordered[:cursor]), [], []
    while cursor < len(ordered):
        start = cursor
        stamp = ordered[cursor]["kickoff"]
        while cursor < len(ordered) and ordered[cursor]["kickoff"] == stamp:
            cursor += 1
        while cursor < len(ordered) and cursor - start < batch_size:
            stamp = ordered[cursor]["kickoff"]
            while cursor < len(ordered) and ordered[cursor]["kickoff"] == stamp:
                cursor += 1
        test = ordered[start:cursor]
        if set(r["outcome"] for r in train) == set(CLASSES):
            model = LogisticRegression(C=.1, solver="lbfgs", max_iter=2000, random_state=42)
            model.fit([feature_vector(r["model_probs"], r["market_probs"]) for r in train],
                      [r["outcome"] for r in train])
            pred = _model_predictions(model, test)
            evaluated.extend(zip(test, pred))
            folds.append({"train_n": len(train), "test_n": len(test),
                          "first_test_kickoff": test[0]["kickoff"].isoformat()})
        train.extend(test)
    if len(evaluated) < 20 or len(folds) < 3:
        return {"status": "INSUFFICIENT_ROLLING_HOLDOUT", "test_n": len(evaluated),
                "folds_n": len(folds), "folds": folds}
    test_rows = [x[0] for x in evaluated]
    learned = metrics(test_rows, [x[1] for x in evaluated])
    raw = metrics(test_rows, [r["model_probs"] for r in test_rows])
    market = metrics(test_rows, [r["market_probs"] for r in test_rows])
    passes = (raw["brier"] - learned["brier"] >= MIN_BRIER_GAIN
              and raw["logloss"] - learned["logloss"] >= MIN_LOGLOSS_GAIN
              and learned["brier"] < market["brier"]
              and learned["logloss"] < market["logloss"])
    return {"status": "PASSED_ALL_BASELINES" if passes else "FAILED_ROLLING_GAIN_GATE",
            "test_n": len(test_rows), "folds_n": len(folds),
            "learned": learned, "raw_model": raw, "market": market,
            "brier_gain_vs_model": raw["brier"] - learned["brier"],
            "logloss_gain_vs_model": raw["logloss"] - learned["logloss"],
            "folds": folds}


def fit_market_divergence_calibrator(rows):
    status = {"status": "MARKET_DIVERGENCE_WAITING_FOR_HISTORY", "history_n": len(rows),
              "train_n": 0, "holdout_n": 0, "rolling_validation_status": "NOT_EVALUATED",
              "activation_reason": f"Requires at least {MIN_HISTORY} unique paired confirmed forecasts."}
    if len(rows) < MIN_HISTORY:
        return {"model": None, "status": status}
    train, holdout = _split(rows)
    if len(train) < MIN_TRAIN or len(holdout) < MIN_HOLDOUT:
        status["status"] = "MARKET_DIVERGENCE_INSUFFICIENT_CHRONOLOGICAL_SPLIT"
        return {"model": None, "status": status}
    if set(r["outcome"] for r in train) != set(CLASSES):
        status["status"] = "MARKET_DIVERGENCE_TRAINING_CLASS_MISSING"
        return {"model": None, "status": status}
    candidate = LogisticRegression(C=.1, solver="lbfgs", max_iter=2000, random_state=42)
    candidate.fit([feature_vector(r["model_probs"], r["market_probs"]) for r in train],
                  [r["outcome"] for r in train])
    predicted = _model_predictions(candidate, holdout)
    learned = metrics(holdout, predicted)
    raw = metrics(holdout, [r["model_probs"] for r in holdout])
    market = metrics(holdout, [r["market_probs"] for r in holdout])
    rolling = rolling_evaluation(rows)
    brier_gain = raw["brier"] - learned["brier"]
    logloss_gain = raw["logloss"] - learned["logloss"]
    status.update({"train_n": len(train), "holdout_n": len(holdout),
        "holdout_learned": learned, "holdout_raw_model": raw, "holdout_market": market,
        "brier_gain_vs_model": round(brier_gain, 6),
        "logloss_gain_vs_model": round(logloss_gain, 6),
        "rolling_validation_status": rolling["status"],
        "rolling_test_n": rolling.get("test_n", 0),
        "rolling_folds_n": rolling.get("folds_n", 0),
        "rolling_metrics": rolling})
    if (brier_gain < MIN_BRIER_GAIN or logloss_gain < MIN_LOGLOSS_GAIN
            or learned["brier"] >= market["brier"]
            or learned["logloss"] >= market["logloss"]
            or rolling["status"] != "PASSED_ALL_BASELINES"):
        status["status"] = "MARKET_DIVERGENCE_NOT_PROMOTED"
        status["activation_reason"] = "Candidate must beat raw model and Betclic market on both scores in chronological holdout and rolling validation."
        return {"model": None, "status": status}
    final = LogisticRegression(C=.1, solver="lbfgs", max_iter=2000, random_state=42)
    final.fit([feature_vector(r["model_probs"], r["market_probs"]) for r in rows],
              [r["outcome"] for r in rows])
    status["status"] = "MARKET_DIVERGENCE_ACTIVE_VALIDATED"
    status["activation_reason"] = "Chronological holdout and rolling tests beat both model and market."
    return {"model": final, "status": status}


def save_validated_market_calibrator(fitted, path=MODEL_PATH):
    if not fitted or fitted.get("model") is None or fitted.get("status", {}).get("status") != "MARKET_DIVERGENCE_ACTIVE_VALIDATED":
        return False
    status = fitted["status"]
    if status.get("rolling_validation_status") != "PASSED_ALL_BASELINES":
        return False
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"schema_version": SCHEMA_VERSION, "classes": list(CLASSES),
               "created_at_utc": datetime.now(timezone.utc).isoformat(),
               "status": status, "model": fitted["model"]}
    handle = tempfile.NamedTemporaryFile(prefix=path.name, suffix=".tmp", dir=path.parent, delete=False)
    temp = Path(handle.name); handle.close()
    try:
        joblib.dump(payload, temp)
        os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink()
    fitted["created_at_utc"] = payload["created_at_utc"]
    return True


def load_validated_market_calibrator(path=MODEL_PATH):
    path = Path(path)
    if not path.is_file():
        return None
    try:
        payload = joblib.load(path)
        model, status = payload.get("model"), payload.get("status", {})
        if payload.get("schema_version") != SCHEMA_VERSION or tuple(payload.get("classes", ())) != CLASSES:
            return None
        if status.get("status") != "MARKET_DIVERGENCE_ACTIVE_VALIDATED" or status.get("rolling_validation_status") != "PASSED_ALL_BASELINES":
            return None
        if set(getattr(model, "classes_", ())) != set(CLASSES) or getattr(model, "n_features_in_", None) != 6:
            return None
        return {"model": model, "status": status, "created_at_utc": payload.get("created_at_utc", "")}
    except Exception as exc:
        print("CALIBRATEUR DIVERGENCE IGNORE :", type(exc).__name__)
        return None


def apply_market_calibrator(model_probs, market_probs, fitted):
    model = fitted.get("model") if fitted else None
    if model is None or not market_probs:
        return dict(zip(CLASSES, model_probs)) if not isinstance(model_probs, dict) else dict(model_probs)
    vector = model.predict_proba([feature_vector(model_probs, market_probs)])[0]
    index = {label: i for i, label in enumerate(model.classes_)}
    result = [float(vector[index[label]]) for label in CLASSES]
    total = sum(result)
    if not math.isfinite(total) or total <= 0:
        return dict(zip(CLASSES, model_probs)) if not isinstance(model_probs, dict) else dict(model_probs)
    return dict(zip(CLASSES, [p / total for p in result]))


def load_and_fit_market_divergence(db_path=DB_PATH, status_path=STATUS_PATH):
    archived = load_completed_market_forecasts(db_path)
    oof = load_walk_forward_market_forecasts()
    rows, merge_audit = combine_archived_and_oof_market_forecasts(archived, oof)
    fitted = fit_market_divergence_calibrator(rows)
    fitted["status"]["durable_calibrator_saved"] = save_validated_market_calibrator(fitted)
    fitted["status"].update(merge_audit)
    fitted["status"]["dataset_source"] = "PRIVATE_CONFIRMED_ARCHIVE_PLUS_TIMESTAMPED_WALK_FORWARD_OOF"
    fitted["status"]["dataset_policy"] = "UNIQUE_PREMATCH_MODEL_AND_MARKET_SNAPSHOTS; OOF MARKET TIME STRICTLY BEFORE KICKOFF"
    path = Path(status_path); path.parent.mkdir(parents=True, exist_ok=True)
    import json
    path.write_text(json.dumps(fitted["status"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("APPRENTISSAGE DIVERGENCE MODELE/MARCHE :", fitted["status"], flush=True)
    return fitted


if __name__ == "__main__":
    load_and_fit_market_divergence()
