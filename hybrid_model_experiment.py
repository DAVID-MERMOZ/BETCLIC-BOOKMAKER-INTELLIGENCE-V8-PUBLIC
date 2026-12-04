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
MIN_TRAIN=18
WEIGHTS=(0.05,0.10,0.15,0.20,0.30,0.40,0.50)

def chronological_training_rows(joined, test):
    """Use only labels known before the test market snapshot.

    A three-hour embargo before the market snapshot is retained as a
    conservative proxy for result publication. If the snapshot timestamp is
    missing, use kickoff minus three hours (never plain kickoff); if neither
    timestamp is available, fail closed and return no training rows.
    """
    market_at = parse_utc(test.get("market_snapshot_utc"))
    reference = market_at or test.get("kickoff")
    if reference is None:
        return []
    cutoff = reference - timedelta(hours=3)
    return [row for row in joined if row["kickoff"] < cutoff]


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
            predictions[w].append({"outcome":test["outcome"],"probs":blended})
    result["chronological_test_n"]=len(market_preds)
    if not market_preds:
        result["status"]="INSUFFICIENT_CLASS_COVERAGE_FOR_WALK_FORWARD"
        return result
    result["market_metrics"]=score_metrics(market_preds)
    result["team_form_metrics"]=score_metrics(team_preds)
    result["blend_metrics"]={}
    for w,rows in predictions.items():
        if rows:
            met=score_metrics(rows)
            result["blend_metrics"][str(w)]=met
    baseline=result["market_metrics"]
    eligible=[]
    for w,met in result["blend_metrics"].items():
        if met["log_loss"]<baseline["log_loss"] and met["brier_score"]<baseline["brier_score"]:
            eligible.append(float(w))
    result["weights_better_on_both_metrics"]=eligible
    result["status"]="BLEND_EXPERIMENT_COMPLETED"
    result["best_weight_by_log_loss"]=min(result["blend_metrics"],
       key=lambda w:result["blend_metrics"][w]["log_loss"])
    result["best_weight_metrics"]=result["blend_metrics"][result["best_weight_by_log_loss"]]
    result["production_enabled"]=False
    return result

def main():
    result=run()
    OUT.parent.mkdir(parents=True,exist_ok=True)
    OUT.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result,ensure_ascii=False,indent=2))
    print("Aucune pondération ne sera activée automatiquement.")
if __name__=="__main__": main()
