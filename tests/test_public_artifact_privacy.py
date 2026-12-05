from pathlib import Path
import unittest


class PublicArtifactPrivacyTests(unittest.TestCase):
    def test_public_artifact_allowlist_contains_only_aggregate_reports(self):
        workflow = Path(".github/workflows/main.yml").read_text(encoding="utf-8")
        marker = "Publier uniquement les indicateurs agreges non sensibles"
        start = workflow.index(marker)
        end = workflow.index("if-no-files-found", start)
        artifact_step = workflow[start:end]

        for required in (
            "reports/market_divergence_learning_status.json",
            "reports/reconciliation_summary.json",
            "reports/history_growth.json",
            "reports/hybrid_market_form_experiment.json",
            "reports/model_release_decision.json",
        ):
            self.assertIn(required, artifact_step)

        for forbidden in (
            "prediction_feedback_status.csv",
            "prediction_history_evaluation.csv",
            "confirmed_prediction_overlap.csv",
            "team_form_predictions.csv",
            "team_form_oof_predictions.csv",
            "todays_sample_predictions.csv",
            "upcoming_team_history_gaps.csv",
            "telegram_prediction_state.json",
            "team_form_model.joblib",
        ):
            self.assertNotIn(forbidden, artifact_step)

    def test_forecast_archive_is_saved_to_private_release_and_public_copy_removed(self):
        workflow = Path(".github/workflows/main.yml").read_text(encoding="utf-8")
        self.assertIn("betclic-learning-private-latest", workflow)
        self.assertIn("DAVID-MERMOZ/BETCLIC-BOOKMAKER-INTELLIGENCE-V8", workflow)
        self.assertIn("gh release delete betclic-learning-public-latest", workflow)
        self.assertIn("Migration initiale de l'ancienne archive publique", workflow)


if __name__ == "__main__":
    unittest.main()
