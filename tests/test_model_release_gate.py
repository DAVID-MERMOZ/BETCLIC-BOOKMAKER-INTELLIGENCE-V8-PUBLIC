import json
import tempfile
import unittest
from pathlib import Path

from model_release_gate import decide


class ModelReleaseGateTests(unittest.TestCase):
    def _run(self, report):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "hybrid.json"
            path.write_text(json.dumps(report), encoding="utf-8")
            return decide(path)

    def _metrics(self, brier, log_loss, ece):
        return {"brier_score": brier, "log_loss": log_loss, "ece_top_label": ece}

    def _report(self):
        return {
            "status": "BLEND_EXPERIMENT_COMPLETED",
            "chronological_test_n": 100,
            "market_metrics": self._metrics(0.61, 1.01, 0.08),
            "team_form_metrics": self._metrics(0.57, 0.96, 0.10),
            "blend_metrics": {
                "0.2": {"brier_score": 0.58, "log_loss": 0.98},
                "0.3": {"brier_score": 0.56, "log_loss": 0.95},
            },
            "calibrated_blend_metrics": {
                "0.2": self._metrics(0.58, 0.98, 0.09),
                "0.3": self._metrics(0.56, 0.95, 0.09),
            },
            "weights_better_on_both_metrics": [0.2, 0.3],
            "final_holdout": {
                "method": "chronological_70_30_weight_selection_then_final_holdout",
                "selection_n": 70,
                "holdout_n": 30,
                "selected_weight": 0.3,
                "selected_weight_selection_metrics": self._metrics(0.56, 0.95, 0.09),
                "selection_market_metrics": self._metrics(0.61, 1.01, 0.08),
                "selection_team_form_metrics": self._metrics(0.57, 0.96, 0.10),
                "holdout_candidate_metrics": self._metrics(0.54, 0.93, 0.09),
                "holdout_market_metrics": self._metrics(0.61, 1.01, 0.08),
                "holdout_team_form_metrics": self._metrics(0.57, 0.96, 0.10),
                "passes_all_gates": True,
                "reason": "FINAL_HOLDOUT_PASSED",
            },
        }

    def test_allows_only_manual_review_when_untouched_holdout_passes(self):
        result = self._run(self._report())
        self.assertEqual(result["decision"], "CANDIDATE_FOR_MANUAL_REVIEW")
        self.assertEqual(result["eligible_blend_weights"], [0.3])
        self.assertEqual(result["final_holdout_n"], 30)
        self.assertFalse(result["production_enabled"])

    def test_reports_robust_bootstrap_but_keeps_manual_review_lock(self):
        report = self._report()
        robust = {
            "available": True,
            "brier_difference_ci_95": [-0.04, -0.01],
            "log_loss_difference_ci_95": [-0.08, -0.02],
        }
        report["final_holdout"]["paired_bootstrap_vs_market"] = robust
        report["final_holdout"]["paired_bootstrap_vs_team_form"] = robust
        result = self._run(report)
        self.assertEqual(result["bootstrap_robustness"], "ROBUST_IMPROVEMENT")
        self.assertEqual(result["decision"], "CANDIDATE_FOR_MANUAL_REVIEW")
        self.assertFalse(result["production_enabled"])

    def test_reports_inconclusive_bootstrap_when_any_interval_crosses_zero(self):
        report = self._report()
        robust = {
            "available": True,
            "brier_difference_ci_95": [-0.04, -0.01],
            "log_loss_difference_ci_95": [-0.08, -0.02],
        }
        uncertain = {
            "available": True,
            "brier_difference_ci_95": [-0.04, 0.01],
            "log_loss_difference_ci_95": [-0.08, -0.02],
        }
        report["final_holdout"]["paired_bootstrap_vs_market"] = robust
        report["final_holdout"]["paired_bootstrap_vs_team_form"] = uncertain
        result = self._run(report)
        self.assertEqual(result["bootstrap_robustness"], "INCONCLUSIVE")
        self.assertEqual(result["decision"], "CANDIDATE_FOR_MANUAL_REVIEW")

    def test_blocks_when_final_holdout_fails(self):
        report = self._report()
        report["final_holdout"]["passes_all_gates"] = False
        report["final_holdout"]["reason"] = "FINAL_HOLDOUT_FAILED"
        result = self._run(report)
        self.assertEqual(result["decision"], "BLOCKED")
        self.assertEqual(result["reason"], "FINAL_HOLDOUT_FAILED")

    def test_rechecks_holdout_metrics_even_if_report_claims_pass(self):
        report = self._report()
        report["final_holdout"]["holdout_candidate_metrics"] = self._metrics(0.58, 0.98, 0.09)
        result = self._run(report)
        self.assertEqual(result["decision"], "BLOCKED")
        self.assertEqual(result["reason"], "FINAL_CHRONOLOGICAL_HOLDOUT_FAILED_RECHECK")

    def test_blocks_missing_final_holdout(self):
        report = self._report()
        del report["final_holdout"]
        result = self._run(report)
        self.assertEqual(result["decision"], "BLOCKED")
        self.assertEqual(result["reason"], "FINAL_CHRONOLOGICAL_HOLDOUT_MISSING")

    def test_blocks_insufficient_final_holdout_sample(self):
        report = self._report()
        report["final_holdout"]["holdout_n"] = 29
        result = self._run(report)
        self.assertEqual(result["decision"], "BLOCKED")
        self.assertEqual(result["reason"], "INSUFFICIENT_SELECTION_OR_FINAL_HOLDOUT_SAMPLE")

    def test_blocks_legacy_report_without_calibrated_metrics(self):
        report = self._report()
        del report["calibrated_blend_metrics"]
        result = self._run(report)
        self.assertEqual(result["decision"], "BLOCKED")
        self.assertEqual(result["reason"], "CALIBRATED_BLEND_METRICS_MISSING")

    def test_blocks_when_team_form_baseline_is_missing(self):
        report = self._report()
        del report["team_form_metrics"]
        result = self._run(report)
        self.assertEqual(result["decision"], "BLOCKED")
        self.assertEqual(result["reason"], "MISSING_OR_INVALID_TEAM_FORM_BASELINE_METRICS")

    def test_blocks_small_chronological_sample(self):
        report = self._report()
        report["chronological_test_n"] = 89
        result = self._run(report)
        self.assertEqual(result["reason"], "INSUFFICIENT_CHRONOLOGICAL_TEST_SAMPLE")
        self.assertFalse(result["production_enabled"])


    def test_blocks_selected_weight_not_present_in_experiment(self):
        report = self._report()
        report["final_holdout"]["selected_weight"] = 0.7
        result = self._run(report)
        self.assertEqual(result["decision"], "BLOCKED")
        self.assertEqual(result["reason"], "FINAL_HOLDOUT_SELECTED_WEIGHT_NOT_TESTED")


if __name__ == "__main__":
    unittest.main()
