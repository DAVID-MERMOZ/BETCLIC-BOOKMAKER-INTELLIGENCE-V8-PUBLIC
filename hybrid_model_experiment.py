"""Validation chronologique d'un ajout progressif de la forme au marché."""
from __future__ import annotations
import json, math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from baseline_market_evaluation import CLASSES, build_dataset, parse_utc, score_metrics
from team_form_model_experiment import build_team_dataset

OUT=Path("reports/hybrid_market_form_experiment.json")
MIN_TRAIN=80
MIN_CALIBRATION_HISTORY=30
ECE_TOLERANCE_VS_MARKET=0.02
TEMPERATURE_GRID=tuple(i / 100 for i in range(70, 201, 5)) + (2.25, 2.5)
WEIGHTS=(0.05,0.10,0.15,0.20,0.30,0.40,0.50)

def availability_cutoff(test):
    """Conservative label-availability cutoff, with a three-hour embargo."""
    market_at = parse_utc(test.get("market_snapshot_utc"))
    reference = market_at or test.get("kickoff")
    return reference - timedelta(hours=3) if reference is not None else None


def chronological_training_rows(joined, test):
    """Use only labels known before the test market snapshot."""
    cutoff = availability_cutoff(test)
    if cutoff is None:
        return []
    return [row for row in joined if row["kickoff"] < cutoff]


def chronological_calibration_rows(previous_predictions, test):
    """Only prior OOF outcomes available before the current forecast cutoff."""
    cutoff = availability_cutoff(test)
    if cutoff is None:
        return []
    return [row for row in previous_predictions if row.get("kickoff") is not None
            and row["kickoff"] < cutoff]


def apply_temperature(probs, temperature):
    """Apply multiclass temperature scaling without changing class support."""
    temperature = float(temperature)
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    logits = {label: math.log(max(1e-12, float(probs[label]))) / temperature
              for label in CLASSES}
    peak = max(logits.values())
    exp_values = {label: math.exp(value - peak) for label, value in logits.items()}
    total = sum(exp_values.values())
    return {label: exp_values[label] / total for label in CLASSES}


def fit_temperature(history):
    """Fit temperature on prior chronological OOF forecasts only."""
    if len(history) < MIN_CALIBRATION_HISTORY:
        return 1.0
    candidates = []
    for temperature in TEMPERATURE_GRID:
        transformed = [{"outcome": row["outcome"],
                        "probs": apply_temperature(row["probs"], temperature)}
                       for row in history]
        metrics = score_metrics(transformed)
        candidates.append((metrics["log_loss"], abs(temperature - 1.0),
                           temperature))
    return min(candidates)[2]


def make_model():
    return Pipeline([("scale",StandardScaler()),
      ("clf",LogisticRegression(C=0.01,solver="lbfgs",max_iter=3000,random_state=42))])

def run():
    market_rows,diag=build_dataset()
    team_rows,rejected=build_team_dataset()
    markets={str(r["match_id"]):r for r in market_rows}
    joined=[]
    for t in team_rows:
        m=markets.get(str(t["match_id"]))
        if m and m["outcome"]==t["outcome"]:
            joined.append({"id":str(t["match_id"]),"kickoff":t["kickoff"],
              "outcome":t["outcome"],"features":t["features"],"market":m["probs"],
              "market_snapshot_utc":m["market_snapshot_utc"]})
    joined.sort(key=lambda x:(x["kickoff"],x["id"]))
    result={"generated_at_utc":datetime.now(timezone.utc).isoformat(),
      "status":"INSUFFICIENT_PAIRED_SAMPLES","paired_n":len(joined),
      "market_diagnostic":diag,"team_form_rejections":rejected,
      "validation":"expanding_window_chronological",
      "experiment":"team_form_only_then_shrunk_probability_blend_with_market",
      "blend_weights_tested":list(WEIGHTS),"production_enabled":False}
    if len(joined)<=MIN_TRAIN:
        return result
    predictions={w:[] for w in WEIGHTS}
    raw_predictions={w:[] for w in WEIGHTS}
    temperatures={w:[] for w in WEIGHTS}
    market_preds=[]
    team_preds=[]
    for i in range(MIN_TRAIN,len(joined)):
        test=joined[i]
        train=chronological_training_rows(joined,test)
        if {r["outcome"] for r in train}!=set(CLASSES): continue
        model=make_model()
        model.fit([r["features"] for r in train],[r["outcome"] for r in train])
        raw=model.predict_proba([test["features"]])[0]
        team={c:0.0 for c in CLASSES}
        for label,p in zip(model.classes_,raw): team[label]=float(p)
        market=test["market"]
        team_preds.append({"outcome":test["outcome"],"probs":team})
        market_preds.append({"outcome":test["outcome"],"probs":market})
        for w in WEIGHTS:
            blended={c:(1-w)*float(market[c])+w*team[c] for c in CLASSES}
            z=sum(blended.values())
            blended={c:p/z for c,p in blended.items()}
            calibration_history=chronological_calibration_rows(raw_predictions[w],test)
            temperature=fit_temperature(calibration_history)
            calibrated=apply_temperature(blended,temperature)
            raw_predictions[w].append({"outcome":test["outcome"],
                "probs":blended,"kickoff":test["kickoff"]})
            predictions[w].append({"outcome":test["outcome"],"probs":calibrated})
            temperatures[w].append({"temperature":temperature,
                "calibration_history_n":len(calibration_history)})
    result["chronological_test_n"]=len(market_preds)
    if not market_preds:
        result["status"]="INSUFFICIENT_CLASS_COVERAGE_FOR_WALK_FORWARD"
        return result
    result["market_metrics"]=score_metrics(market_preds)
    result["team_form_metrics"]=score_metrics(team_preds)
    result["blend_metrics"]={}
    result["calibrated_blend_metrics"]={}
    result["temperature_summary"]={}
    for w,rows in predictions.items():
        if rows:
            result["calibrated_blend_metrics"][str(w)]=score_metrics(rows)
            result["blend_metrics"][str(w)]=score_metrics(raw_predictions[w])
            vals=[x["temperature"] for x in temperatures[w]]
            result["temperature_summary"][str(w)]={
                "n":len(vals),"min":round(min(vals),4),"max":round(max(vals),4),
                "mean":round(sum(vals)/len(vals),4),
                "n_with_prior_calibration":sum(
                    1 for x in temperatures[w]
                    if x["calibration_history_n"]>=MIN_CALIBRATION_HISTORY)}
    baseline=result["market_metrics"]
    raw_eligible=[]
    for w,met in result["blend_metrics"].items():
        if met["log_loss"]<baseline["log_loss"] and met["brier_score"]<baseline["brier_score"]:
            raw_eligible.append(float(w))
    result["weights_better_on_both_metrics"]=raw_eligible
    calibrated_eligible=[]
    market_ece=baseline.get("ece_top_label")
    for w,met in result["calibrated_blend_metrics"].items():
        form=result["team_form_metrics"]
        beats_both=(met["log_loss"]<baseline["log_loss"]
            and met["brier_score"]<baseline["brier_score"]
            and met["log_loss"]<form["log_loss"]
            and met["brier_score"]<form["brier_score"])
        ece_ok=(market_ece is not None and met.get("ece_top_label") is not None
            and met["ece_top_label"]<=market_ece+ECE_TOLERANCE_VS_MARKET)
        if beats_both and ece_ok:
            calibrated_eligible.append(float(w))
    result["calibrated_weights_better_on_all_gates"]=calibrated_eligible
    result["calibration_policy"]={
        "method":"online_multiclass_temperature_scaling",
        "minimum_prior_oof_predictions":MIN_CALIBRATION_HISTORY,
        "availability_embargo_hours":3,
        "ece_tolerance_vs_market":ECE_TOLERANCE_VS_MARKET,
        "production_enabled":False}
    result["status"]="BLEND_EXPERIMENT_COMPLETED"
    result["best_weight_by_log_loss"]=min(result["blend_metrics"],
       key=lambda w:result["blend_metrics"][w]["log_loss"])
    result["best_weight_metrics"]=result["blend_metrics"][result["best_weight_by_log_loss"]]
    result["best_calibrated_weight_by_log_loss"]=min(result["calibrated_blend_metrics"],
       key=lambda w:result["calibrated_blend_metrics"][w]["log_loss"])
    result["best_calibrated_weight_metrics"]=result["calibrated_blend_metrics"][
       result["best_calibrated_weight_by_log_loss"]]
    result["production_enabled"]=False
    return result

def main():
    result=run()
    OUT.parent.mkdir(parents=True,exist_ok=True)
    OUT.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result,ensure_ascii=False,indent=2))
    print("Aucune pondération ne sera activée automatiquement.")
if __name__=="__main__": main()
