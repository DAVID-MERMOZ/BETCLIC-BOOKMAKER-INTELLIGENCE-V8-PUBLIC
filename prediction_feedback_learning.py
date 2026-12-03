"""Guarded feedback learning from completed archived pre-match forecasts.

A feedback audit/training attempt is triggered at each new multiple of ten
confirmed unique matches. Between thresholds, no model is fitted or changed.
Calibration still requires the minimum sample and chronological holdout gains.
The private SQLite database is opened read-only.
"""
import csv
import hashlib
import math
import os
import sqlite3
import tempfile
import joblib
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from sklearn.linear_model import LogisticRegression

CLASSES = ("HOME", "DRAW", "AWAY")
MIN_HISTORY = 80
FEEDBACK_AUDIT_INTERVAL = 10
MIN_TRAIN = 50
MIN_HOLDOUT = 20
MIN_BRIER_GAIN = 0.002
MIN_LOGLOSS_GAIN = 0.005
DB_PATH = Path("data/betclic_history.db")
STATUS_PATH = Path("reports/prediction_feedback_status.csv")
CALIBRATOR_PATH = Path("artifacts/feedback_calibrator.joblib")
CALIBRATOR_SCHEMA_VERSION = 1


def parse_time(value):
    if not value:
        return None
    try:
        stamp = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if stamp.tzinfo is None:
            stamp = stamp.replace(tzinfo=timezone.utc)
        return stamp.astimezone(timezone.utc)
    except (TypeError, ValueError, OverflowError):
        return None


def valid_probs(row):
    try:
        probs = [float(row[k]) for k in ("prob_home", "prob_draw", "prob_away")]
    except (TypeError, ValueError, KeyError, OverflowError):
        return None
    if any(not math.isfinite(p) or p < 0 or p > 1 for p in probs):
        return None
    if abs(sum(probs) - 1.0) > 0.001:
        return None
    return probs


def log_features(probs):
    return [math.log(max(1e-6, p)) for p in probs]


def metrics(rows, predicted):
    if not rows:
        return None
    brier = logloss = 0.0
    for row, probs in zip(rows, predicted):
        actual = row["outcome"]
        brier += sum((probs[i] - float(actual == label)) ** 2
                     for i, label in enumerate(CLASSES))
        logloss -= math.log(max(1e-15, probs[CLASSES.index(actual)]))
    n = len(rows)
    return {"n": n, "brier": brier / n, "logloss": logloss / n}


def _model_predictions(model, rows):
    class_index = {label: i for i, label in enumerate(model.classes_)}
    result = []
    for vector in model.predict_proba([log_features(r["probs"]) for r in rows]):
        result.append([float(vector[class_index[label]]) for label in CLASSES])
    return result


def audit_raw_probability_timing(rows):
    """Classify raw-probability snapshots by kickoff timing without training on them."""
    pre_match = post_match = invalid_time = 0
    pre_match_ids = set()
    for row in rows:
        kickoff = parse_time(row.get("kickoff_utc"))
        generated = parse_time(row.get("generated_at_utc"))
        if kickoff is None or generated is None:
            invalid_time += 1
        elif generated < kickoff:
            pre_match += 1
            if row.get("match_id") is not None:
                pre_match_ids.add(str(row["match_id"]))
        else:
            post_match += 1
    return {
        "pre_kickoff_snapshots": pre_match,
        "pre_kickoff_unique_matches": len(pre_match_ids),
        "post_kickoff_snapshots": post_match,
        "invalid_timestamp_snapshots": invalid_time,
    }



OOF_PATH = Path("reports/team_form_oof_predictions.csv")


def load_walk_forward_oof_forecasts(csv_path=OOF_PATH):
    """Load unique historical forecasts produced by strict expanding-window replay."""
    path = Path(csv_path)
    if not path.is_file():
        return []
    grouped = {}
    conflicts = set()
    with path.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            if row.get("source") != "TEAM_FORM_EXPANDING_WINDOW_OOF":
                continue
            key = (row.get("match_key_hash") or "").strip()
            kickoff = parse_time(row.get("kickoff_utc"))
            if not key or kickoff is None or row.get("outcome") not in CLASSES:
                continue
            try:
                if int(row.get("base_train_n") or 0) < 80:
                    continue
            except (TypeError, ValueError, OverflowError):
                continue
            probs = valid_probs(row)
            if probs is None:
                continue
            item = {
                "match_id": key, "kickoff": kickoff,
                "outcome": row["outcome"], "probs": probs,
            }
            if key in grouped and (
                grouped[key]["outcome"] != item["outcome"]
                or grouped[key]["kickoff"] != item["kickoff"]
                or grouped[key]["probs"] != item["probs"]
            ):
                conflicts.add(key)
            else:
                grouped[key] = item
    for key in conflicts:
        grouped.pop(key, None)
    return sorted(grouped.values(), key=lambda row: (row["kickoff"], row["match_id"]))


def load_completed_forecasts(db_path=DB_PATH):
    """Return one latest valid strictly pre-kickoff forecast per confirmed match."""
    path = Path(db_path).resolve()
    if not path.is_file():
        return []
    uri = f"file:{path.as_posix()}?mode=ro"
    with sqlite3.connect(uri, uri=True) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only=ON")
        tables = {r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")}
        if "prediction_history" not in tables:
            print("FEEDBACK_HISTORY_AUDIT :", {
                "status": "PREDICTION_HISTORY_TABLE_MISSING",
                "eligible_forecasts": 0,
            }, flush=True)
            return []
        columns = {r[1] for r in conn.execute("PRAGMA table_info(prediction_history)")}
        raw_columns = {"model_raw_prob_home", "model_raw_prob_draw", "model_raw_prob_away"}
        has_raw = raw_columns.issubset(columns)
        has_feedback_status = "feedback_status" in columns
        has_feedback_created = "feedback_calibrator_created_at_utc" in columns
        has_model_status = "model_status" in columns
        total_rows = conn.execute("SELECT COUNT(*) FROM prediction_history").fetchone()[0]
        confirmed_rows = conn.execute(
            "SELECT COUNT(*) FROM prediction_history WHERE actual_outcome IS NOT NULL"
        ).fetchone()[0]
        total_raw = confirmed_with_raw = 0
        pending_raw_rows = []
        if has_raw:
            total_raw = conn.execute("""
                SELECT COUNT(*) FROM prediction_history
                WHERE model_raw_prob_home IS NOT NULL
                  AND model_raw_prob_draw IS NOT NULL
                  AND model_raw_prob_away IS NOT NULL
            """).fetchone()[0]
            pending_raw_rows = [dict(r) for r in conn.execute("""
                SELECT match_id, generated_at_utc, kickoff_utc
                FROM prediction_history
                WHERE actual_outcome IS NULL
                  AND model_raw_prob_home IS NOT NULL
                  AND model_raw_prob_draw IS NOT NULL
                  AND model_raw_prob_away IS NOT NULL
            """)]
            confirmed_with_raw = conn.execute("""
                SELECT COUNT(*) FROM prediction_history
                WHERE actual_outcome IS NOT NULL
                  AND model_raw_prob_home IS NOT NULL
                  AND model_raw_prob_draw IS NOT NULL
                  AND model_raw_prob_away IS NOT NULL
            """).fetchone()[0]
        pending_raw = len(pending_raw_rows)
        pending_timing = audit_raw_probability_timing(pending_raw_rows)
        raw_select = (
            "model_raw_prob_home, model_raw_prob_draw, model_raw_prob_away"
            if has_raw else "NULL AS model_raw_prob_home, NULL AS model_raw_prob_draw, NULL AS model_raw_prob_away"
        )
        feedback_select = (
            "feedback_status" if has_feedback_status else "'UNKNOWN_FEEDBACK_STATUS' AS feedback_status"
        )
        created_select = (
            "feedback_calibrator_created_at_utc" if has_feedback_created
            else "'' AS feedback_calibrator_created_at_utc"
        )
        model_select = "model_status" if has_model_status else "'' AS model_status"
        rows = [dict(r) for r in conn.execute(f"""
            SELECT match_id, generated_at_utc, kickoff_utc,
                   prob_home, prob_draw, prob_away,
                   {raw_select}, {feedback_select}, {created_select}, {model_select},
                   actual_outcome, actual_home_score, actual_away_score
            FROM prediction_history
            WHERE actual_outcome IS NOT NULL
        """)]

    grouped = defaultdict(list)
    legacy_raw_eligible = 0
    for row in rows:
        if row.get("actual_outcome") not in CLASSES:
            continue
        kickoff = parse_time(row.get("kickoff_utc"))
        generated = parse_time(row.get("generated_at_utc"))
        raw_probs = valid_probs({
            "prob_home": row.get("model_raw_prob_home"),
            "prob_draw": row.get("model_raw_prob_draw"),
            "prob_away": row.get("model_raw_prob_away"),
        })
        legacy_status = str(row.get("feedback_status") or "")
        calibrator_created = str(row.get("feedback_calibrator_created_at_utc") or "").strip()
        legacy_model_status = str(row.get("model_status") or "")
        legacy_is_proven_raw = (
            not calibrator_created
            and legacy_model_status == "EXPERIMENTAL_NOT_VALIDATED"
            and (
                legacy_status == "LEGACY_NO_FEEDBACK_FIELD"
                or legacy_status.startswith("FEEDBACK_DISABLED_")
            )
        )
        used_legacy_raw = False
        if raw_probs is None and legacy_is_proven_raw:
            raw_probs = valid_probs(row)
            used_legacy_raw = raw_probs is not None
        if not kickoff or not generated or generated >= kickoff or raw_probs is None:
            continue
        if used_legacy_raw:
            legacy_raw_eligible += 1
        row["_kickoff"] = kickoff
        row["_generated"] = generated
        row["probs"] = raw_probs
        grouped[str(row["match_id"])].append(row)

    selected = []
    for match_id, forecasts in grouped.items():
        outcomes = {
            (r["actual_outcome"], r.get("actual_home_score"),
             r.get("actual_away_score")) for r in forecasts
        }
        if len(outcomes) != 1:
            continue
        outcome, home_score, away_score = next(iter(outcomes))
        try:
            home_score, away_score = int(home_score), int(away_score)
        except (TypeError, ValueError, OverflowError):
            continue
        derived = "HOME" if home_score > away_score else (
            "AWAY" if home_score < away_score else "DRAW")
        if outcome != derived:
            continue
        forecasts.sort(key=lambda r: (r["_generated"], str(r.get("match_id"))))
        selected.append({
            "match_id": match_id, "kickoff": forecasts[-1]["_kickoff"],
            "generated": forecasts[-1]["_generated"],
            "outcome": outcome, "probs": forecasts[-1]["probs"],
        })
    selected.sort(key=lambda r: (r["kickoff"], r["match_id"]))
    confirmed_timing = audit_raw_probability_timing(rows)
    raw_confirmed_rows = [
        row for row in rows
        if valid_probs({
            "prob_home": row.get("model_raw_prob_home"),
            "prob_draw": row.get("model_raw_prob_draw"),
            "prob_away": row.get("model_raw_prob_away"),
        }) is not None
    ]
    raw_confirmed_timing = audit_raw_probability_timing(raw_confirmed_rows)
    raw_pre_kickoff_rows = raw_confirmed_timing["pre_kickoff_snapshots"]
    print("FEEDBACK_HISTORY_AUDIT :", {
        "status": "AUDITED",
        "total_snapshots": total_rows,
        "confirmed_snapshots": confirmed_rows,
        "total_raw_probability_snapshots": total_raw,
        "pending_raw_probability_snapshots": pending_raw,
        "pending_raw_pre_kickoff_snapshots": pending_timing["pre_kickoff_snapshots"],
        "pending_raw_unique_pre_kickoff_matches": pending_timing["pre_kickoff_unique_matches"],
        "pending_raw_post_kickoff_snapshots": pending_timing["post_kickoff_snapshots"],
        "pending_raw_invalid_timestamp_snapshots": pending_timing["invalid_timestamp_snapshots"],
        "confirmed_with_raw_probability_snapshots": confirmed_with_raw,
        "legacy_raw_eligible_snapshots": legacy_raw_eligible,
        "legacy_raw_policy": "ONLY_EXPLICIT_FEEDBACK_DISABLED_OR_PRE_FEEDBACK_ARTIFACTS_WITHOUT_CALIBRATOR_TIMESTAMP",
        "confirmed_pre_kickoff_snapshots": confirmed_timing["pre_kickoff_snapshots"],
        "raw_probability_pre_kickoff_snapshots": raw_pre_kickoff_rows,
        "unique_eligible_forecasts": len(selected),
        "excluded_invalid_or_conflicting_raw_snapshots": max(0, confirmed_with_raw - raw_pre_kickoff_rows),
    }, flush=True)
    return selected


def _chronological_split(rows):
    kickoffs = sorted({r["kickoff"] for r in rows})
    if len(kickoffs) < 2:
        return [], []
    target = max(1, min(len(kickoffs) - 1, int(len(kickoffs) * 0.75)))
    # Keep simultaneous kickoffs together, but move the boundary by whole
    # kickoff groups when ties would leave the holdout one or more rows short.
    # This preserves the hard train/holdout minimums whenever a valid split exists.
    candidates = sorted(
        range(1, len(kickoffs)),
        key=lambda index: (abs(index - target), index),
    )
    for cut in candidates:
        cutoff = kickoffs[cut]
        train = [r for r in rows if r["kickoff"] < cutoff]
        holdout = [r for r in rows if r["kickoff"] >= cutoff]
        if len(train) >= MIN_TRAIN and len(holdout) >= MIN_HOLDOUT:
            return train, holdout
    return [], []


def rolling_calibration_evaluation(rows, initial_train_n=50, batch_size=5):
    """Strict expanding-window evaluation of fixed C=0.1 feedback calibration.

    Test batches are predicted only from earlier fixtures. Simultaneous kickoff
    groups are never split. This is a second, independent robustness gate in
    addition to the final chronological holdout.
    """
    ordered = sorted(rows, key=lambda r: (r["kickoff"], str(r["match_id"])))
    if len(ordered) <= initial_train_n:
        return {"status": "INSUFFICIENT_ROWS", "test_n": 0, "folds_n": 0}
    cursor = min(initial_train_n, len(ordered))
    if cursor < len(ordered):
        boundary = ordered[cursor - 1]["kickoff"]
        while cursor < len(ordered) and ordered[cursor]["kickoff"] == boundary:
            cursor += 1
    train = list(ordered[:cursor])
    evaluated = []
    folds = []
    while cursor < len(ordered):
        start = cursor
        kickoff = ordered[cursor]["kickoff"]
        while cursor < len(ordered) and ordered[cursor]["kickoff"] == kickoff:
            cursor += 1
        while cursor < len(ordered) and cursor - start < batch_size:
            kickoff = ordered[cursor]["kickoff"]
            while cursor < len(ordered) and ordered[cursor]["kickoff"] == kickoff:
                cursor += 1
        test = ordered[start:cursor]
        if set(r["outcome"] for r in train) != set(CLASSES):
            train.extend(test)
            continue
        model = LogisticRegression(C=0.1, solver="lbfgs", max_iter=2000,
                                   random_state=42)
        model.fit([log_features(r["probs"]) for r in train],
                  [r["outcome"] for r in train])
        raw_probs = [r["probs"] for r in test]
        calibrated_probs = _model_predictions(model, test)
        raw_score = metrics(test, raw_probs)
        calibrated_score = metrics(test, calibrated_probs)
        evaluated.extend(zip(test, raw_probs, calibrated_probs))
        folds.append({
            "train_n": len(train), "test_n": len(test),
            "train_last_kickoff": train[-1]["kickoff"].isoformat(),
            "test_first_kickoff": test[0]["kickoff"].isoformat(),
            "raw_brier": round(raw_score["brier"], 6),
            "calibrated_brier": round(calibrated_score["brier"], 6),
            "raw_logloss": round(raw_score["logloss"], 6),
            "calibrated_logloss": round(calibrated_score["logloss"], 6),
        })
        train.extend(test)
    if len(evaluated) < 20 or len(folds) < 3:
        return {
            "status": "INSUFFICIENT_ROLLING_HOLDOUT",
            "test_n": len(evaluated), "folds_n": len(folds),
            "folds": folds,
        }
    test_rows = [item[0] for item in evaluated]
    raw = metrics(test_rows, [item[1] for item in evaluated])
    calibrated = metrics(test_rows, [item[2] for item in evaluated])
    brier_gain = raw["brier"] - calibrated["brier"]
    logloss_gain = raw["logloss"] - calibrated["logloss"]
    passed = brier_gain >= MIN_BRIER_GAIN and logloss_gain >= MIN_LOGLOSS_GAIN
    return {
        "status": "PASSED_BOTH_METRICS" if passed else "FAILED_ROLLING_GAIN_GATE",
        "test_n": len(test_rows), "folds_n": len(folds),
        "raw_brier": round(raw["brier"], 6),
        "calibrated_brier": round(calibrated["brier"], 6),
        "raw_logloss": round(raw["logloss"], 6),
        "calibrated_logloss": round(calibrated["logloss"], 6),
        "brier_gain": round(brier_gain, 6),
        "logloss_gain": round(logloss_gain, 6),
        "folds": folds,
    }


def fit_feedback_calibrator(rows):
    """Fit only after chronological holdout proves minimum gains on both scores."""
    status = {
        "status": "FEEDBACK_DISABLED_INSUFFICIENT_HISTORY",
        "history_n": len(rows), "train_n": 0, "holdout_n": 0,
        "raw_brier": "", "calibrated_brier": "",
        "raw_logloss": "", "calibrated_logloss": "",
        "brier_gain": "", "logloss_gain": "",
        "activation_reason": "Minimum 80 unique completed pre-match forecasts required.",
        "rolling_validation_status": "NOT_EVALUATED",
        "rolling_test_n": 0, "rolling_folds_n": 0,
        "rolling_brier_gain": "", "rolling_logloss_gain": "",
    }
    if len(rows) < MIN_HISTORY:
        status["activation_reason"] = (
            f"Waiting for {MIN_HISTORY} unique confirmed pre-match forecasts; "
            f"currently {len(rows)}.")
        status["next_audit_at"] = MIN_HISTORY
        return {"model": None, "status": status}

    # Advance the training sample only at ten-match milestones. Between
    # milestones, reuse the last complete milestone's data so a previously
    # validated calibrator remains available without incorporating 1-9 new
    # outcomes prematurely.
    remainder = len(rows) % FEEDBACK_AUDIT_INTERVAL
    audit_n = len(rows) - remainder
    audit_rows = rows[-audit_n:]
    status["audit_sample_n"] = audit_n
    status["audit_first_kickoff_utc"] = audit_rows[0]["kickoff"].isoformat()
    status["audit_last_kickoff_utc"] = audit_rows[-1]["kickoff"].isoformat()
    rolling = rolling_calibration_evaluation(rows)
    status["rolling_validation_status"] = rolling["status"]
    status["rolling_test_n"] = rolling.get("test_n", 0)
    status["rolling_folds_n"] = rolling.get("folds_n", 0)
    status["rolling_raw_brier"] = rolling.get("raw_brier", "")
    status["rolling_calibrated_brier"] = rolling.get("calibrated_brier", "")
    status["rolling_raw_logloss"] = rolling.get("raw_logloss", "")
    status["rolling_calibrated_logloss"] = rolling.get("calibrated_logloss", "")
    status["rolling_brier_gain"] = rolling.get("brier_gain", "")
    status["rolling_logloss_gain"] = rolling.get("logloss_gain", "")
    status["next_audit_at"] = audit_n + FEEDBACK_AUDIT_INTERVAL
    train, holdout = _chronological_split(audit_rows)
    status["train_n"], status["holdout_n"] = len(train), len(holdout)
    if len(train) < MIN_TRAIN or len(holdout) < MIN_HOLDOUT:
        status["status"] = "FEEDBACK_DISABLED_INSUFFICIENT_HOLDOUT"
        status["activation_reason"] = "Chronological train/holdout minimums not met."
        return {"model": None, "status": status}
    if set(r["outcome"] for r in train) != set(CLASSES):
        status["status"] = "FEEDBACK_DISABLED_TRAINING_CLASS_MISSING"
        status["activation_reason"] = "Training window must contain all 3 outcomes."
        return {"model": None, "status": status}

    model = LogisticRegression(C=0.1, solver="lbfgs", max_iter=2000,
                              random_state=42)
    model.fit([log_features(r["probs"]) for r in train],
              [r["outcome"] for r in train])
    raw = metrics(holdout, [r["probs"] for r in holdout])
    corrected = metrics(holdout, _model_predictions(model, holdout))
    brier_gain = raw["brier"] - corrected["brier"]
    logloss_gain = raw["logloss"] - corrected["logloss"]
    status.update({
        "raw_brier": round(raw["brier"], 6),
        "calibrated_brier": round(corrected["brier"], 6),
        "raw_logloss": round(raw["logloss"], 6),
        "calibrated_logloss": round(corrected["logloss"], 6),
        "brier_gain": round(brier_gain, 6),
        "logloss_gain": round(logloss_gain, 6),
    })
    if brier_gain < MIN_BRIER_GAIN or logloss_gain < MIN_LOGLOSS_GAIN:
        status["status"] = "FEEDBACK_DISABLED_NO_ROBUST_HOLDOUT_GAIN"
        status["activation_reason"] = (
            "Calibration must improve holdout Brier by >=0.002 and Log Loss by >=0.005.")
        return {"model": None, "status": status}
    if rolling["status"] != "PASSED_BOTH_METRICS":
        status["status"] = "FEEDBACK_DISABLED_NO_ROLLING_HOLDOUT_GAIN"
        status["activation_reason"] = (
            "Fixed C=0.1 calibration must also improve both Brier and Log Loss "
            "on at least 20 strictly walk-forward predictions across at least 3 folds.")
        return {"model": None, "status": status}

    final_model = LogisticRegression(C=0.1, solver="lbfgs", max_iter=2000,
                                     random_state=42)
    final_model.fit([log_features(r["probs"]) for r in audit_rows],
                    [r["outcome"] for r in audit_rows])
    status["status"] = "FEEDBACK_ACTIVE_VALIDATED_ON_CHRONOLOGICAL_HOLDOUT"
    status["activation_reason"] = "Both holdout metrics improved above pre-set minimum gains."
    return {"model": final_model, "status": status}


def apply_calibrator(probs, fitted):
    """Apply validated calibration and preserve the caller's probability shape.

    The prediction pipeline passes a {HOME, DRAW, AWAY} mapping; feedback
    training helpers/tests may pass a three-item sequence. Never turn a
    mapping into a list of its keys.
    """
    is_mapping = isinstance(probs, dict)
    raw = [float(probs[label]) for label in CLASSES] if is_mapping else list(probs)

    def restore(values):
        return dict(zip(CLASSES, values)) if is_mapping else list(values)

    model = fitted.get("model") if fitted else None
    if model is None:
        return restore(raw)
    vector = model.predict_proba([log_features(raw)])[0]
    index = {label: i for i, label in enumerate(model.classes_)}
    calibrated = [float(vector[index[label]]) for label in CLASSES]
    total = sum(calibrated)
    if not math.isfinite(total) or total <= 0:
        return restore(raw)
    return restore([p / total for p in calibrated])


def write_status(status, output=STATUS_PATH):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fields = list(status)
    with output.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerow(status)


def save_validated_calibrator(fitted, output=CALIBRATOR_PATH):
    """Atomically persist only a calibrator that passed the chronological gate."""
    if not fitted or fitted.get("model") is None:
        return False
    status = fitted.get("status", {})
    if status.get("status") != "FEEDBACK_ACTIVE_VALIDATED_ON_CHRONOLOGICAL_HOLDOUT":
        return False
    if status.get("rolling_validation_status") != "PASSED_BOTH_METRICS":
        return False
    if int(status.get("rolling_test_n", 0)) < 20 or int(status.get("rolling_folds_n", 0)) < 3:
        return False
    if float(status.get("rolling_brier_gain", -1)) < MIN_BRIER_GAIN:
        return False
    if float(status.get("rolling_logloss_gain", -1)) < MIN_LOGLOSS_GAIN:
        return False
    model = fitted["model"]
    if set(getattr(model, "classes_", ())) != set(CLASSES):
        return False
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": CALIBRATOR_SCHEMA_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "classes": list(CLASSES),
        "status": dict(status),
        "model": model,
    }
    handle = tempfile.NamedTemporaryFile(
        prefix=output.name + ".", suffix=".tmp", dir=output.parent, delete=False
    )
    temp_path = Path(handle.name)
    handle.close()
    try:
        joblib.dump(payload, temp_path)
        os.replace(temp_path, output)
    finally:
        if temp_path.exists():
            temp_path.unlink()
    fitted["created_at_utc"] = payload["created_at_utc"]
    return True


def load_validated_calibrator(path=CALIBRATOR_PATH):
    """Load only a compatible, previously validated private calibrator."""
    path = Path(path)
    if not path.is_file():
        return None
    try:
        payload = joblib.load(path)
        model = payload.get("model")
        if payload.get("schema_version") != CALIBRATOR_SCHEMA_VERSION:
            return None
        if tuple(payload.get("classes", ())) != CLASSES:
            return None
        payload_status = payload.get("status", {})
        if payload_status.get("status") != (
            "FEEDBACK_ACTIVE_VALIDATED_ON_CHRONOLOGICAL_HOLDOUT"
        ):
            return None
        if payload_status.get("rolling_validation_status") != "PASSED_BOTH_METRICS":
            return None
        if int(payload_status.get("rolling_test_n", 0)) < 20 or int(payload_status.get("rolling_folds_n", 0)) < 3:
            return None
        if float(payload_status.get("rolling_brier_gain", -1)) < MIN_BRIER_GAIN:
            return None
        if float(payload_status.get("rolling_logloss_gain", -1)) < MIN_LOGLOSS_GAIN:
            return None
        if set(getattr(model, "classes_", ())) != set(CLASSES):
            return None
        if getattr(model, "n_features_in_", None) != len(CLASSES):
            return None
        return {
            "model": model,
            "status": payload["status"],
            "created_at_utc": payload.get("created_at_utc", ""),
        }
    except Exception as exc:
        print("CALIBRATEUR FEEDBACK IGNORE :", type(exc).__name__)
        return None


def combine_archived_and_oof_forecasts(archived_rows, oof_rows):
    """Merge same-model forecast sources while deduplicating canonical Betclic IDs.

    OOF match IDs are SHA-256 fingerprints of the canonical Betclic match_id.
    Archived rows retain that ID, so overlapping fixtures can be removed
    without fuzzy team/date matching. On a same-ID label/date conflict, both
    records are excluded rather than guessing which one is correct.
    """
    archive_by_hash = {}
    for row in archived_rows:
        key = hashlib.sha256(str(row["match_id"]).encode("utf-8")).hexdigest()[:24]
        archive_by_hash[key] = row
    oof_by_hash = {str(row["match_id"]): row for row in oof_rows}
    overlap = set(archive_by_hash) & set(oof_by_hash)
    conflicts = set()
    for key in overlap:
        archived = archive_by_hash[key]
        oof = oof_by_hash[key]
        if (archived["kickoff"].date() != oof["kickoff"].date()
                or archived["outcome"] != oof["outcome"]):
            conflicts.add(key)
    combined = [
        row for key, row in archive_by_hash.items() if key not in conflicts
    ]
    combined.extend(
        row for key, row in oof_by_hash.items()
        if key not in overlap and key not in conflicts
    )
    combined.sort(key=lambda row: (row["kickoff"], str(row["match_id"])))
    return combined, {
        "archive_n": len(archived_rows),
        "oof_n": len(oof_rows),
        "overlap_deduplicated_n": len(overlap - conflicts),
        "conflicting_same_id_excluded_n": len(conflicts),
        "combined_unique_n": len(combined),
    }


def load_and_fit(db_path=DB_PATH, status_path=STATUS_PATH):
    archived_rows = load_completed_forecasts(db_path)
    oof_rows = load_walk_forward_oof_forecasts()
    rows, merge_audit = combine_archived_and_oof_forecasts(archived_rows, oof_rows)
    if archived_rows and oof_rows:
        source = "ARCHIVED_RAW_PREMATCH_PLUS_WALK_FORWARD_OOF_DEDUPLICATED"
    elif len(archived_rows) >= MIN_HISTORY:
        source = "ARCHIVED_RAW_PREMATCH_FEEDBACK"
    elif len(oof_rows) >= MIN_HISTORY:
        source = "TEAM_FORM_EXPANDING_WINDOW_OOF"
    elif len(oof_rows) > len(archived_rows):
        source = "TEAM_FORM_EXPANDING_WINDOW_OOF_INSUFFICIENT"
    else:
        source = "ARCHIVED_RAW_PREMATCH_INSUFFICIENT"
    fitted = fit_feedback_calibrator(rows)
    fitted["status"]["dataset_source"] = source
    fitted["status"]["archived_raw_history_n"] = len(archived_rows)
    fitted["status"]["walk_forward_oof_n"] = len(oof_rows)
    fitted["status"].update(merge_audit)
    persisted = save_validated_calibrator(fitted)
    fitted["status"]["durable_calibrator_saved"] = persisted
    write_status(fitted["status"], status_path)
    print("APPRENTISSAGE PAR RETOUR D'EXPERIENCE :", fitted["status"])
    print("Predictions historiques uniques confirmees :", fitted["status"]["history_n"])
    print("Prochain audit feedback :", fitted["status"].get("next_audit_at", ""))
    print("Statut :", fitted["status"]["status"])
    print("Calibrateur durable sauvegarde :", persisted)
    return fitted


if __name__ == "__main__":
    load_and_fit()
