import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]


class PublicDataSafetyTests(unittest.TestCase):
    def test_main_workflow_uploads_only_aggregate_reports(self):
        workflow = (ROOT / ".github" / "workflows" / "main.yml").read_text(encoding="utf-8")
        artifact = workflow.split(
            "name: betclic-aggregate-reports-", 1
        )[1].split("if-no-files-found", 1)[0]
        for required in (
            "reports/market_divergence_learning_status.json",
            "reports/reconciliation_summary.json",
            "reports/history_growth.json",
            "reports/hybrid_market_form_experiment.json",
            "reports/model_release_decision.json",
        ):
            self.assertIn(required, artifact)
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
            "match_validation_registry.csv",
        ):
            self.assertNotIn(forbidden, artifact)

    def test_pilot_workflow_does_not_publish_private_fixture_artifacts(self):
        workflow = (ROOT / ".github" / "workflows" / "pilot-validation.yml").read_text(
            encoding="utf-8"
        )
        self.assertNotIn("actions/upload-artifact@", workflow)

    def test_experimental_pilot_never_sends_production_telegram_messages(self):
        workflow = (ROOT / ".github" / "workflows" / "pilot-validation.yml").read_text(
            encoding="utf-8"
        )
        self.assertIn("PILOT_TELEGRAM_SKIPPED", workflow)
        self.assertNotIn("run: python telegram_notify.py", workflow)
        self.assertNotIn("TELEGRAM_BOT_TOKEN", workflow)
        self.assertNotIn("TELEGRAM_CHAT_ID", workflow)

    def test_human_registry_is_synced_only_to_private_repository(self):
        workflow = (ROOT / ".github" / "workflows" / "main.yml").read_text(encoding="utf-8")
        section = workflow.split(
            "name: Construire et synchroniser les candidats de validation", 1
        )[1].split("name: Appliquer uniquement les validations humaines explicites", 1)[0]
        self.assertIn("python match_validation_registry.py", section)
        self.assertIn("/tmp/betclic-private-validation/reports/match_validation_registry.csv", section)
        self.assertIn("git -C /tmp/betclic-private-validation add", section)
        self.assertIn("git -C /tmp/betclic-private-validation push", section)
        self.assertNotIn("actions/upload-artifact", section)
        self.assertNotIn("reports/match_validation_registry.csv", workflow.split(
            "name: betclic-aggregate-reports-", 1
        )[1].split("if-no-files-found", 1)[0])

    def test_public_human_validation_registry_is_not_tracked(self):
        import subprocess

        tracked = subprocess.run(
            ["git", "ls-files", "--error-unmatch",
             "reports/match_validation_registry.csv"],
            cwd=ROOT, capture_output=True, text=True,
        )
        self.assertEqual(
            tracked.returncode, 1,
            "The human validation registry must never be tracked in the public repository.",
        )

        ignore_lines = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
        self.assertIn("/reports/*", ignore_lines)
        self.assertNotIn("!/reports/match_validation_registry.csv", ignore_lines)

        workflow = (ROOT / ".github" / "workflows" / "main.yml").read_text(encoding="utf-8")
        restore = workflow.index("name: Restaurer le registre prive de validation humaine")
        build = workflow.index("name: Construire et synchroniser les candidats de validation")
        self.assertLess(restore, build)
        self.assertIn(
            "cp /tmp/betclic-private-validation/reports/match_validation_registry.csv reports/match_validation_registry.csv",
            workflow,
        )

    def test_public_telegram_state_has_only_hashed_prediction_references(self):
        state = json.loads(
            (ROOT / "reports" / "telegram_prediction_state.json").read_text(encoding="utf-8")
        )
        self.assertIn(state["version"], (2, 3))
        for entry in state["sources"].values():
            self.assertIn("match_count", entry)
            self.assertIn("sent_at_utc", entry)
            if state["version"] == 2:
                self.assertEqual(set(entry), {"signature", "match_count", "sent_at_utc"})
                self.assertEqual(len(entry["signature"]), 64)
            else:
                self.assertTrue(set(entry).issubset({
                    "predictions", "legacy_signature", "match_count", "sent_at_utc"
                }))
                for key_hash, signature in entry.get("predictions", {}).items():
                    self.assertEqual(len(key_hash), 64)
                    self.assertEqual(len(signature), 64)
                if entry.get("legacy_signature"):
                    self.assertEqual(len(entry["legacy_signature"]), 64)
        for entry in state.get("pending", {}).values():
            self.assertEqual(len(entry["signature"]), 64)
            for key_hash, signature in entry.get("row_signatures", {}).items():
                self.assertEqual(len(key_hash), 64)
                self.assertEqual(len(signature), 64)
        serialized = json.dumps(state)
        self.assertNotIn("match_id", serialized)
        self.assertNotIn("match_name", serialized)
        self.assertNotIn("prob_home", serialized)

    def test_public_learning_archive_is_sanitized_before_model_training(self):
        workflow = (ROOT / ".github" / "workflows" / "main.yml").read_text(encoding="utf-8")
        restore = workflow.index("name: Restaurer l'archive privee des predictions (migration incluse)")
        initialize = workflow.index("name: Initialiser l'archive privee si absente")
        sanitize = workflow.index("name: Assainir l'archive privee avant tout apprentissage")
        train = workflow.index("name: Evaluer le modele independant de forme des equipes")
        save = workflow.index("name: Sauvegarder l'archive privee des predictions pre-match")
        import_archive = workflow.index("name: Importer les snapshots pre-match de l'archive privee dans la base privee")
        self.assertLess(restore, initialize)
        self.assertLess(initialize, sanitize)
        self.assertLess(sanitize, train)
        self.assertLess(train, save)
        self.assertLess(save, import_archive)
        store = (ROOT / "prediction_learning_store.py").read_text(encoding="utf-8")
        importer = (ROOT / "import_public_prediction_archive.py").read_text(encoding="utf-8")
        self.assertIn("sanitize_forecast_archive", store)
        self.assertIn("ARCHIVE_DB", importer)
        self.assertIn("betclic-learning-private-latest", workflow)
        self.assertIn("DAVID-MERMOZ/BETCLIC-BOOKMAKER-INTELLIGENCE-V8", workflow)
        self.assertIn("gh release delete betclic-learning-public-latest", workflow)
        self.assertIn("validated_match_links", workflow)
        self.assertIn("actual_outcome", workflow)
        self.assertNotIn("gh release upload betclic-learning-public-latest", workflow)

    def test_database_diagnostic_does_not_dump_sqlite_rows(self):
        source = (ROOT / "database_diagnostic.py").read_text(encoding="utf-8")
        self.assertNotIn('print("  ", row)', source)
        self.assertNotIn("examples = conn.execute", source)
        self.assertIn("Détails des lignes d’exemple masqués", source)

    def test_odds_alert_logs_query_only_aggregate_types(self):
        from odds_analysis import show_recent_alerts

        class FakeConnection:
            query = ""

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def execute(self, query, params):
                self.query = query
                return self

            def fetchall(self):
                return [("ODDS_CHANGED",), ("SUSPENSION_CHANGED",)]

        connection = FakeConnection()
        output = StringIO()
        with patch("odds_analysis.get_connection", return_value=connection):
            with redirect_stdout(output):
                show_recent_alerts()
        self.assertIn("Alertes récentes (détails masqués) : 2", output.getvalue())
        self.assertNotIn("match_name", connection.query)
        self.assertNotIn("selection_name", connection.query)
        self.assertNotIn("Private Fixture", output.getvalue())


if __name__ == "__main__":
    unittest.main()
