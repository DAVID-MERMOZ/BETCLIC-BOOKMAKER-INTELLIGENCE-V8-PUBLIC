"""Verrou strict de promotion: aucun modele experimental n'est active automatiquement.

Le candidat doit battre le marche sur Brier ET LogLoss sur au moins 30
predictions walk-forward appariées. Meme si ce seuil passe, le statut reste
CANDIDATE_FOR_MANUAL_REVIEW: le passage en production exige un contrôle séparé.
"""
from __future__ import annotations
import json
from datetime import datetime, timezone
from pathlib import Path

SOURCE = Path("reports/hybrid_market_form_experiment.json")
OUTPUT = Path("reports/model_release_decision.json")
MIN_CHRONOLOGICAL_TEST = 30


def decide():
    decision = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": str(SOURCE),
        "minimum_chronological_test_n": MIN_CHRONOLOGICAL_TEST,
        "production_enabled": False,
        "decision": "BLOCKED",
        "reason": "HYBRID_EVALUATION_REPORT_MISSING",
    }
    if not SOURCE.is_file():
        return decision

    report = json.loads(SOURCE.read_text(encoding="utf-8"))
    test_n = int(report.get("chronological_test_n") or 0)
    eligible = report.get("weights_better_on_both_metrics") or []
    market = report.get("market_metrics") or {}
    blends = report.get("blend_metrics") or {}

    decision.update({
        "hybrid_status": report.get("status"),
        "chronological_test_n": test_n,
        "market_metrics": market,
        "eligible_blend_weights": eligible,
        "production_enabled": False,
    })

    if test_n < MIN_CHRONOLOGICAL_TEST:
        decision["reason"] = "INSUFFICIENT_CHRONOLOGICAL_TEST_SAMPLE"
        return decision
    if not eligible:
        decision["reason"] = "NO_BLEND_BEATS_MARKET_ON_BRIER_AND_LOGLOSS"
        return decision

    valid_weights = []
    for weight in eligible:
        metrics = blends.get(str(weight)) or blends.get(str(float(weight)))
        if not metrics:
            continue
        if (metrics.get("brier_score") is not None
                and metrics.get("log_loss") is not None
                and market.get("brier_score") is not None
                and market.get("log_loss") is not None
                and metrics["brier_score"] < market["brier_score"]
                and metrics["log_loss"] < market["log_loss"]):
            valid_weights.append(float(weight))

    if not valid_weights:
        decision["reason"] = "METRIC_CROSSCHECK_FAILED"
        return decision

    decision["decision"] = "CANDIDATE_FOR_MANUAL_REVIEW"
    decision["reason"] = "CHRONOLOGICAL_GATE_PASSED_BUT_MANUAL_REVIEW_REQUIRED"
    decision["eligible_blend_weights"] = valid_weights
    # Jamais d'activation automatique, même si le test est positif.
    decision["production_enabled"] = False
    return decision


def main():
    result = decide()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                      encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print("VERROU PRODUCTION : reste ferme jusqu'a validation manuelle.")


if __name__ == "__main__":
    main()
