import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import reconciliation_summary


class ReconciliationSummaryTests(unittest.TestCase):
    def _write_csv(self, folder, name, rows):
        path = Path(folder) / name
        fields = sorted({key for row in rows for key in row}) or ["empty"]
        with path.open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    def test_summary_contains_only_aggregate_diagnostics(self):
        with tempfile.TemporaryDirectory() as folder:
            self._write_csv(folder, "matches_to_review.csv", [
                {"betclic_match_id": "private-1"},
                {"betclic_match_id": "private-1"},
                {"betclic_match_id": "private-2"},
            ])
            self._write_csv(folder, "unmatched_matches.csv", [
                {"diagnostic_reason": "SIMILARITE_EQUIPE_INSUFFISANTE",
                 "best_rejected_provider": "sportscore",
                 "best_home_similarity": "0.72", "best_away_similarity": "0.61",
                 "betclic_match": "Secret Home - Secret Away",
                 "provider_match_id": "provider-secret"},
                {"diagnostic_reason": "AUCUN_RESULTAT_FOURNISSEUR_DANS_12H",
                 "best_rejected_provider": "",
                 "best_home_similarity": "", "best_away_similarity": "",
                 "betclic_match_id": "private-3"},
            ])
            self._write_csv(folder, "non_evaluable_matches.csv", [
                {"decision": "IDENTIFIANT_BETCLIC_ABSENT"},
                {"decision": "NON_EVALUABLE_FORMAT_OU_DATE"},
            ])
            with patch.object(reconciliation_summary, "REPORTS", Path(folder)):
                reconciliation_summary.main()
            payload = json.loads((Path(folder) / "reconciliation_summary.json").read_text())
            self.assertEqual(payload["candidate_rows"], 3)
            self.assertEqual(payload["candidate_matches_distinct"], 2)
            self.assertEqual(payload["unmatched_matches"], 2)
            self.assertEqual(payload["unmatched_causes"]["SIMILARITE_EQUIPE_INSUFFISANTE"], 1)
            self.assertEqual(payload["best_rejected_provider_counts"]["sportscore"], 1)
            self.assertEqual(payload["best_rejected_min_team_similarity_buckets"]["DE_0_50_A_0_64"], 1)
            self.assertEqual(payload["best_rejected_min_team_similarity_buckets"]["NON_DISPONIBLE"], 1)
            self.assertEqual(payload["missing_betclic_ids"], 1)
            serialized = json.dumps(payload)
            for forbidden in ("Secret Home", "Secret Away", "private-1", "provider-secret"):
                self.assertNotIn(forbidden, serialized)

    def test_similarity_buckets_use_the_weaker_team_score(self):
        self.assertEqual(
            reconciliation_summary._similarity_bucket(
                {"best_home_similarity": "0.95", "best_away_similarity": "0.79"}
            ),
            "DE_0_65_A_0_79",
        )
        self.assertEqual(
            reconciliation_summary._similarity_bucket(
                {"best_home_similarity": "0.82", "best_away_similarity": "0.81"}
            ),
            "AU_MOINS_0_80",
        )

    def test_missing_required_csv_fails_closed(self):
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(reconciliation_summary, "REPORTS", Path(folder)):
                with self.assertRaises(SystemExit):
                    reconciliation_summary.main()


if __name__ == "__main__":
    unittest.main()
