import csv
import tempfile
import unittest
from pathlib import Path

import match_results_report as report
import match_validation_registry as registry


class MatchReconciliationTests(unittest.TestCase):
    def test_team_alias_and_suffix_normalization(self):
        self.assertEqual(report.norm("West Ham"), report.norm("West Ham United"))
        self.assertEqual(report.norm("Tottenham"), report.norm("Tottenham Hotspur"))

    def test_audited_exact_aliases_cover_rejected_provider_labels(self):
        pairs = [
            ("Sporting Portugal", "Sporting Clube de Portugal"),
            ("Holywell Town", "Holywell"),
            ("Penybont", "Pen-y-Bont FC"),
            ("Angers", "Angers SCO"),
            ("Lincoln", "Lincoln City FC"),
            ("Racing Santander", "Real Racing Club de Santander"),
            ("Blackburn", "Blackburn Rovers FC"),
            ("Asteras Tripoli", "Asteras Aktor"),
            ("Slavia Prague", "SK Slavia Praha"),
            ("Lille", "Lille OSC"),
            ("Atletico Mineiro", "CA Mineiro"),
            ("Inter Milan", "FC Internazionale Milano"),
            ("Golden Arrows", "Lamontville Golden Arrows"),
            ("Neftchi", "FC Neftci Baku"),
            ("Club Bruges", "Club Brugge KV"),
            ("Celta Vigo", "RC Celta"),
            ("Isloch", "FK Isloch Minsk"),
            ("Ironi Kiryat Shmona", "Hapoel Kiryat Shmona"),
            ("Araz-Naxçivan PFK", "Araz Nakhchivan"),
            ("Roma", "AS Roma"),
            ("Finlande", "Finland"),
            ("Italie", "Italy"),
            ("Islande", "Iceland"),
            ("Corinthians", "SC Corinthians Paulista"),
        ]
        for betclic, provider in pairs:
            with self.subTest(betclic=betclic, provider=provider):
                self.assertEqual(report.norm(betclic), report.norm(provider))

    def test_aliases_do_not_override_women_squad_protection(self):
        self.assertFalse(report.squad_compatible("Finland Women", "Finland"))
        self.assertFalse(report.squad_compatible("Portugal Women", "Portugal"))

    def test_split_teams_requires_delimited_match_name(self):
        self.assertEqual(report.split_teams("Arsenal - Chelsea"), ("Arsenal", "Chelsea"))
        self.assertEqual(report.split_teams("ArsenalChelsea"), (None, None))

    def test_squad_types_must_match(self):
        self.assertTrue(report.squad_compatible("Arsenal", "Arsenal FC"))
        self.assertFalse(report.squad_compatible("Arsenal Women", "Arsenal"))
        self.assertFalse(report.squad_compatible("Club U19", "Club"))

    def test_date_score_and_candidate_threshold(self):
        self.assertEqual(report.date_similarity(0), 1.0)
        self.assertEqual(report.date_similarity(12), 0.0)
        self.assertEqual(report.MIN_CANDIDATE_SCORE, 0.75)
        # Le seuil historique 0.62 était inférieur au minimum de 0.72
        # induit par les deux similarités minimales de 0.80.
        minimum = 0.45 * 0.80 + 0.45 * 0.80
        self.assertAlmostEqual(minimum, 0.72)

    def test_registry_keeps_human_decision_and_diagnostics(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source.csv"
            target = Path(tmp) / "registry.csv"
            row = {
                "betclic_match_id": "b1", "betclic_match": "A - B",
                "betclic_date": "2026-11-29", "provider": "sportscore",
                "provider_match_id": "p1", "diagnostic_reason": "CANDIDAT_PRESENT",
                "validation_status": "PENDING",
            }
            with source.open("w", newline="", encoding="utf-8-sig") as f:
                writer = csv.DictWriter(f, fieldnames=row.keys())
                writer.writeheader()
                writer.writerow(row)
            registry.build_registry(source, target, "test-run")
            saved = next(csv.DictReader(target.open(encoding="utf-8-sig")))
            saved["validation_status"] = "CONFIRMED"
            saved["validated_by"] = "human"
            with target.open("w", newline="", encoding="utf-8-sig") as f:
                writer = csv.DictWriter(f, fieldnames=registry.FIELDS)
                writer.writeheader()
                writer.writerow(saved)
            registry.build_registry(source, target, "next-run")
            final = next(csv.DictReader(target.open(encoding="utf-8-sig")))
            self.assertEqual(final["validation_status"], "CONFIRMED")
            self.assertEqual(final["validated_by"], "human")
            self.assertEqual(final["diagnostic_reason"], "CANDIDAT_PRESENT")


if __name__ == "__main__":
    unittest.main()
