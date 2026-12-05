import csv
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from match_results_report import norm, split_teams, similarity, parse_date, squad_profile, squad_compatible, date_similarity, diagnostic_reason, load_manual_confirmed_ids, load_non_evaluable_fixtures, build_non_evaluable_report_row, MAX_DATE_DELTA_HOURS, split_historical_and_upcoming


class MatchReportTests(unittest.TestCase):
    def test_team_normalization_handles_accents_and_club_suffixes(self):
        self.assertEqual(norm("São Paulo FC"), norm("Sao Paulo"))

    def test_team_normalization_preserves_meaningful_words(self):
        self.assertNotEqual(norm("The Athletic"), norm("Athletic"))
        self.assertNotEqual(norm("Deportivo Cali"), norm("Cali"))

    def test_exact_documented_team_aliases(self):
        aliases = [
            ("QPR", "Queens Park Rangers"),
            ("Naples", "SSC Napoli"),
            ("Kyoto", "Kyoto Sanga"),
            ("Western Sydney", "Western Sydney Wanderers FC"),
            ("Derby", "Derby County FC"),
            ("West Ham", "West Ham United FC"),
        ]
        for short_name, canonical_name in aliases:
            with self.subTest(short_name=short_name):
                self.assertEqual(norm(short_name), norm(canonical_name))
                self.assertEqual(similarity(short_name, canonical_name), 1.0)

    def test_additional_provider_short_names_normalize_exactly(self):
        aliases = [
            ("Stoke", "Stoke City FC"),
            ("Birmingham", "Birmingham City FC"),
            ("Wolverhampton", "Wolverhampton Wanderers FC"),
            ("Charlton", "Charlton Athletic FC"),
            ("Côme", "Como 1907"),
            ("Séville", "Sevilla FC"),
            ("Betis", "Real Betis Balompié"),
            ("UNAM Pumas", "Pumas UNAM"),
            ("Monterrey", "Rayados de Monterrey"),
            ("Bucheon", "Bucheon FC 1995"),
            ("Jeju United", "Jeju SK FC"),
        ]
        for short_name, canonical_name in aliases:
            with self.subTest(short_name=short_name):
                self.assertEqual(norm(short_name), norm(canonical_name))
                self.assertEqual(similarity(short_name, canonical_name), 1.0)

    def test_audited_exact_provider_variants_normalize(self):
        aliases = [
            ("Real Sociedad", "Real Sociedad de Fútbol"),
            ("Remo", "Remo - PA"),
            ("Corinthians", "Corinthians - SP"),
            ("Al Wahda Abu Dhabi", "Al Wahda(UAE)"),
        ]
        for short_name, provider_name in aliases:
            with self.subTest(short_name=short_name):
                self.assertEqual(norm(short_name), norm(provider_name))
                self.assertEqual(similarity(short_name, provider_name), 1.0)

    def test_december_audit_exact_club_variants_normalize_without_threshold_changes(self):
        aliases = [
            ("Hull", "Hull City FC"),
            ("Brighton", "Brighton & Hove Albion"),
            ("Bologna", "Bologna FC 1909"),
            ("Udinese", "Udinese Calcio"),
            ("Sassuolo", "US Sassuolo Calcio"),
            ("Genoa", "Genoa CFC"),
            ("Rennes", "Stade Rennais FC"),
            ("Milan AC", "AC Milan"),
            ("Frosinone", "Frosinone Calcio"),
            ("Salzbourg", "Red Bull Salzburg"),
            ("Olympiakos", "Olympiacos Piraeus"),
            ("Brann-Bergen", "Brann"),
            ("AGF Aarhus", "Aarhus AGF"),
            ("Egnatia", "KF Egnatia Rrogozhine"),
            ("Kuopio PS", "KuPS"),
            ("Levy Bereg Kiev", "FC Livyi Bereh"),
            ("Willem II", "Willem II Tilburg"),
            ("Obolon Kiev", "Obolon Kyiv"),
            ("Zorya Louhansk", "Zorya"),
            ("Brabrand IF", "Brabrand"),
            ("Bahia - BA", "Bahia Salvador BA"),
            ("Atlético Mineiro - MG", "Atlético Mineiro"),
            ("Deportivo Toluca", "Toluca"),
            ("Guadalajara Chivas", "Club Deportivo Guadalajara"),
            ("Dunkerque", "USL Dunkerque"),
            ("Hibernians FC Paola", "Hibernians FC"),
            ("Dungannon", "Dungannon Swifts"),
            ("Ballymena", "Ballymena United"),
            ("APOEL Nicosie", "APOEL Nicosia"),
            ("Olympiakos Nicosie", "Olympiakos Nicosia"),
            ("Ujpest Budapest", "Újpest FC"),
            ("Paksi SE", "Paksi FC"),
            ("Epicentr Dunaivtsi", "Epitsentr Dunayivtsi"),
            ("Japon F.", "Japan Women"),
            ("Brésil F.", "Brazil Women"),
            ("Norvège F.", "Norway Women"),
            ("Pays de Galles F.", "Wales Women"),
            ("Bologne", "Bologna FC 1909"),
            ("Ajax Amsterdam", "AFC Ajax"),
            ("Twente", "FC Twente Enschede"),
            ("Zalgiris Kaunas", "FK Kauno Zalgiris"),
            ("Pologne F.", "Poland Women"),
            ("Nouvelle-Zélande F.", "New Zealand Women"),
            ("AEK Athènes", "PAE AEK"),
            ("NEOM SC", "NEOM Sports Club"),
            ("Slovénie F.", "Slovenia Women"),
            ("Irlande F.", "Ireland Women"),
            ("Ouzbékistan F.", "Uzbekistan Women"),
            ("Pays-Bas F.", "Netherlands Women"),
            ("Angleterre F.", "England Women"),
            ("Afrique du Sud F.", "South Africa Women"),
            ("Racing FC Union Luxembourg", "Racing Union Luxemburg"),
            ("Renaissance Ezzmamra", "Renaissance Zmamra"),
            ("MAT Maghrib Association Tetouan", "Maghrib Association Tetouan"),
            ("Zalaegerszegi", "Zalaegerszegi TE"),
            ("Bukovina Chernovtsy", "Bukovyna Chernivtsi"),
            ("Chernomorets Odessa", "Chornomorets Odesa"),
            ("Havre AC", "Le Havre AC"),
            ("Amazulu Durban", "AmaZulu"),
            ("Kifisias AE", "AE Kifisias"),
            ("Zrinjski Mostar", "HSK Zrinjski Mostar"),
            ("Briton Ferry", "Briton Ferry Llansawel AFC"),
            ("Nyiregyhaza Spartacus FC", "Nyiregyhaza"),
        ]
        for short_name, provider_name in aliases:
            with self.subTest(short_name=short_name):
                self.assertEqual(norm(short_name), norm(provider_name))
                self.assertEqual(similarity(short_name, provider_name), 1.0)

    def test_new_aliases_do_not_remove_squad_identity_or_match_partials(self):
        self.assertFalse(squad_compatible("Hull City B", "Hull City"))
        self.assertEqual(squad_profile("Willem II"), set())
        self.assertEqual(squad_profile("Bayern II"), {"reserve"})
        self.assertNotEqual(norm("Willem"), norm("Willem II"))
        self.assertFalse(squad_compatible("Brighton Academy", "Brighton & Hove Albion"))
        self.assertNotEqual(norm("Brighton United"), norm("Brighton & Hove Albion"))
        self.assertNotEqual(norm("Genoa United"), norm("Genoa CFC"))

    def test_officially_renamed_clubs_keep_the_same_exact_identity(self):
        aliases = [
            ("Hapoel Katamon", "Hapoel Jerusalem"),
            ("NK Publikum Celje", "NK Celje"),
        ]
        for old_name, current_name in aliases:
            with self.subTest(old_name=old_name):
                self.assertEqual(norm(old_name), norm(current_name))
                self.assertEqual(similarity(old_name, current_name), 1.0)

    def test_aliases_are_exact_not_partial(self):
        self.assertNotEqual(norm("QPR United"), norm("Queens Park Rangers"))
        self.assertNotEqual(norm("Naples United"), norm("SSC Napoli"))

    def test_common_club_abbreviations_expand_at_token_level(self):
        self.assertEqual(norm("Manchester Utd"), norm("Manchester United"))
        self.assertEqual(norm("Charlton Ath"), norm("Charlton Athletic"))

    def test_abbreviation_expansion_preserves_squad_identity(self):
        self.assertFalse(squad_compatible("Arsenal Women", "Arsenal"))
        self.assertFalse(squad_compatible("Bayern II", "Bayern"))

    def test_team_normalization_handles_hyphens(self):
        self.assertEqual(norm("Al-Ain"), norm("Al Ain"))

    def test_split_teams_supports_common_delimiters(self):
        self.assertEqual(split_teams("Manchester City - Fulham"), ("Manchester City", "Fulham"))
        self.assertEqual(split_teams("Team A vs. Team B"), ("Team A", "Team B"))
        self.assertEqual(split_teams("Team A @ Team B"), ("Team A", "Team B"))

    def test_split_teams_does_not_split_unspaced_team_hyphen(self):
        self.assertEqual(split_teams("Al-Ain"), (None, None))

    def test_squad_profile_detects_women_youth_and_reserve(self):
        self.assertEqual(squad_profile("Arsenal Women"), {"women"})
        self.assertEqual(squad_profile("Barcelona U19"), {"youth"})
        self.assertEqual(squad_profile("Bayern II"), {"reserve"})

    def test_french_womens_marker_matches_provider_women_label(self):
        self.assertEqual(squad_profile("Arsenal F."), {"women"})
        self.assertEqual(squad_profile("Arsenal Women"), {"women"})
        self.assertTrue(squad_compatible("Arsenal F.", "Arsenal Women"))
        self.assertEqual(similarity("Arsenal F.", "Arsenal Women"), 1.0)

    def test_womens_marker_does_not_match_mens_first_team(self):
        self.assertFalse(squad_compatible("Arsenal F.", "Arsenal"))
        self.assertEqual(norm("Paris FC F."), norm("Paris FC Women"))

    def test_squad_compatibility_rejects_different_squads(self):
        self.assertTrue(squad_compatible("Arsenal", "Arsenal FC"))
        self.assertFalse(squad_compatible("Arsenal", "Arsenal Women"))
        self.assertFalse(squad_compatible("Bayern", "Bayern II"))
        self.assertFalse(squad_compatible("Ajax U21", "Ajax"))

    def test_similarity_rejects_empty_names(self):
        self.assertEqual(similarity("", "Fulham"), 0.0)

    def test_date_similarity_uses_actual_matching_window(self):
        self.assertEqual(date_similarity(0), 1.0)
        self.assertEqual(date_similarity(MAX_DATE_DELTA_HOURS), 0.0)
        self.assertEqual(date_similarity(MAX_DATE_DELTA_HOURS + 1), 0.0)

    def test_diagnostic_reason_distinguishes_all_cases(self):
        cases = [
            ((0, 0, 0, 0), "AUCUN_RESULTAT_FOURNISSEUR_DANS_12H"),
            ((4, 0, 0, 0), "PROFIL_EQUIPE_INCOMPATIBLE"),
            ((4, 3, 0, 0), "SIMILARITE_EQUIPE_INSUFFISANTE"),
            ((4, 3, 2, 0), "SCORE_CANDIDAT_SOUS_SEUIL"),
            ((4, 3, 2, 1), "CANDIDAT_PRESENT"),
        ]
        for args, expected in cases:
            with self.subTest(args=args):
                self.assertEqual(diagnostic_reason(*args), expected)

    def test_only_source_confirmed_manual_rows_are_removed_from_unmatched(self):
        rows = [
            {"betclic_match_id": "manual-1", "candidate_id": "candidate-1", "score": "2-1",
             "provider_match_id": "provider-1", "validation_status": "CONFIRMED",
             "validated_by": "manual_source_review",
             "validation_notes": "Source A https://example.com/a ; Source B https://scores.example.org/b"},
            {"betclic_match_id": "manual-conflict", "candidate_id": "candidate-conflict-a",
             "provider_match_id": "provider-conflict-a", "score": "2-1",
             "validation_status": "CONFIRMED", "validated_by": "manual_source_review",
             "validation_notes": "Source A https://example.com/a ; Source B https://example.com/b"},
            {"betclic_match_id": "manual-conflict", "candidate_id": "candidate-conflict-b",
             "provider_match_id": "provider-conflict-b", "score": "0-1",
             "validation_status": "PENDING", "validated_by": "manual_source_review",
             "validation_notes": "Source A https://example.com/a ; Source B https://example.com/b"},
            {"betclic_match_id": "no-sources", "candidate_id": "candidate-2", "score": "1-0",
             "provider_match_id": "provider-2", "validation_status": "CONFIRMED",
             "validated_by": "manual_source_review",
             "validation_notes": "Only one source https://example.com/a"},
            {"betclic_match_id": "same-host", "candidate_id": "candidate-same-host", "score": "1-0",
             "provider_match_id": "provider-same-host", "validation_status": "CONFIRMED",
             "validated_by": "manual_source_review",
             "validation_notes": "Source A https://example.com/a ; Source B https://www.example.com/b"},
            {"betclic_match_id": "pending", "candidate_id": "candidate-3", "score": "1-0",
             "provider_match_id": "provider-3", "validation_status": "PENDING",
             "validated_by": "manual_source_review",
             "validation_notes": "Source A https://example.com/a ; Source B https://example.com/b"},
            {"betclic_match_id": "automatic", "candidate_id": "candidate-4", "score": "1-0",
             "provider_match_id": "provider-4", "validation_status": "CONFIRMED",
             "validated_by": "provider_auto_match",
             "validation_notes": "Source A https://example.com/a ; Source B https://example.com/b"},
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "registry.csv"
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            self.assertEqual(load_manual_confirmed_ids(path), {"manual-1"})

    def test_non_evaluable_registry_loads_only_explicit_postponed_or_abandoned_statuses(self):
        rows = [
            {"betclic_match_id": "postponed-1", "fixture_status": "POSTPONED",
             "non_evaluable_reason": "Fixture postponed", "score_at_abandonment": ""},
            {"betclic_match_id": "abandoned-1", "fixture_status": "ABANDONED",
             "non_evaluable_reason": "Abandoned at half-time", "score_at_abandonment": "0-2 at HT"},
            {"betclic_match_id": "invalid-1", "fixture_status": "PENDING",
             "non_evaluable_reason": "Not confirmed", "score_at_abandonment": ""},
            {"betclic_match_id": "", "fixture_status": "POSTPONED",
             "non_evaluable_reason": "Missing identity", "score_at_abandonment": ""},
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "non_evaluable.csv"
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            loaded = load_non_evaluable_fixtures(path)
        self.assertEqual(set(loaded), {"postponed-1", "abandoned-1"})
        self.assertEqual(loaded["abandoned-1"]["score_at_abandonment"], "0-2 at HT")

    def test_non_evaluable_report_never_promotes_interim_score_to_final_score(self):
        match = {
            "match_id": 123,
            "match_name": "Home - Away",
            "match_date": "2026-11-28T12:00:00Z",
            "competition_name": "Test League",
        }
        fixture = {
            "fixture_status": "ABANDONED",
            "non_evaluable_reason": "Match abandoned at half-time",
            "score_at_abandonment": "0-2 at half-time",
        }
        row = build_non_evaluable_report_row(match, fixture)
        self.assertEqual(row["decision"], "NON_EVALUABLE_ABANDONED")
        self.assertEqual(row["score"], "")
        self.assertIn("0-2 at half-time", row["best_rejected_match"])

    def test_historical_gap_split_excludes_recent_and_upcoming_matches(self):
        rows = [
            {"betclic_date": "2026-12-05T00:00:00Z", "betclic_match": "Past - Match"},
            {"betclic_date": "2026-12-05T04:00:00Z", "betclic_match": "Recent - Match"},
            {"betclic_date": "2026-12-06T12:00:00Z", "betclic_match": "Future - Match"},
            {"betclic_date": "invalid", "betclic_match": "Unknown - Date"},
        ]
        historical, upcoming = split_historical_and_upcoming(
            rows,
            now_utc=datetime(2026, 12, 5, 9, 0, tzinfo=timezone.utc),
            grace_hours=6,
        )
        self.assertEqual([row["betclic_match"] for row in historical], ["Past - Match"])
        self.assertEqual(
            [row["betclic_match"] for row in upcoming],
            ["Recent - Match", "Future - Match", "Unknown - Date"],
        )

    def test_parse_date_accepts_utc_and_rejects_invalid(self):
        self.assertIsNotNone(parse_date("2026-11-20T12:00:00Z"))
        self.assertIsNone(parse_date("not-a-date"))


if __name__ == "__main__":
    unittest.main()
