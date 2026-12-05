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

    def _report(self):
        return {
            "status": "BLEND_EXPERIMENT_COMPLETED",
            "chronological_test_n": 88,
            "market_metrics": {
                "brier_score": 0.61, "log_loss": 1.01, "ece_top_label": 0.08
            },
            "team_form_metrics": {
                "brier_score": 0.57, "log_loss": 0.96, "ece_top_label": 0.10
            },
            "blend_metrics": {
                "0.2": {"brier_score": 0.58, "log_loss": 0.98},
                "0.3": {"brier_score": 0.56, "log_loss": 0.95},
            },
            "calibrated_blend_metrics": {
                "0.2": {
                    "brier_score": 0.58, "log_loss": 0.98, "ece_top_label": 0.09
                },
                "0.3": {
                    "brier_score": 0.56, "log_loss": 0.95, "ece_top_label": 0.09
                },
            },
            "weights_better_on_both_metrics": [0.2, 0.3],
        }

    def test_blocks_blend_that_beats_market_but_not_team_form(self):
        report = self._report()
        report["calibrated_blend_metrics"]["0.2"] = {
            "brier_score": 0.58, "log_loss": 0.98, "ece_top_label": 0.09
        }
        report["calibrated_blend_metrics"]["0.3"] = {
            "brier_score": 0.572, "log_loss": 0.965, "ece_top_label": 0.09
        }
        result = self._run(report)
        self.assertEqual(result["decision"], "BLOCKED")
        self.assertEqual(
            result["reason"],
            "NO_CALIBRATED_BLEND_MEETS_BRIER_LOGLOSS_AND_ECE_GATES",
        )
        self.assertFalse(result["production_enabled"])

    def test_allows_only_manual_review_when_calibrated_blend_beats_all_gates(self):
        result = self._run(self._report())
        self.assertEqual(result["decision"], "CANDIDATE_FOR_MANUAL_REVIEW")
        self.assertEqual(result["eligible_blend_weights"], [0.3])
        self.assertFalse(result["production_enabled"])

    def test_blocks_candidate_with_materially_worse_ece(self):
        report = self._report()
        report["calibrated_blend_metrics"]["0.3"]["ece_top_label"] = 0.13
        result = self._run(report)
        self.assertEqual(result["decision"], "BLOCKED")
        self.assertEqual(
            result["reason"],
            "NO_CALIBRATED_BLEND_MEETS_BRIER_LOGLOSS_AND_ECE_GATES",
        )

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
        self.assertEqual(
            result["reason"], "MISSING_OR_INVALID_TEAM_FORM_BASELINE_METRICS"
        )

    def test_blocks_small_chronological_sample(self):
        report = self._report()
        report["chronological_test_n"] = 29
        result = self._run(report)
        self.assertEqual(result["reason"], "INSUFFICIENT_CHRONOLOGICAL_TEST_SAMPLE")
        self.assertFalse(result["production_enabled"])


if __name__ == "__main__":
    unittest.main()
