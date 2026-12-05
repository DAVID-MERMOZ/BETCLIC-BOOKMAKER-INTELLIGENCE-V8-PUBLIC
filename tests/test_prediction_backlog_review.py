import sqlite3
import unittest
from datetime import datetime, timezone

from prediction_backlog_review import build_backlog


class PredictionBacklogReviewTests(unittest.TestCase):
    def setUp(self):
        self.conn = sqlite3.connect(":memory:")
        self.conn.executescript("""
            CREATE TABLE prediction_history (
                match_id TEXT, match_name TEXT, kickoff_utc TEXT,
                generated_at_utc TEXT, prob_home REAL, prob_draw REAL,
                prob_away REAL
            );
            CREATE TABLE validated_match_links (
                betclic_match_id TEXT, home_score INTEGER, away_score INTEGER,
                validation_status TEXT
            );
            INSERT INTO prediction_history VALUES
              ('m1','Arsenal - Chelsea','2026-12-01T20:00:00Z',
               '2026-12-01T18:00:00Z',0.5,0.25,0.25),
              ('m1','Arsenal - Chelsea','2026-12-01T20:00:00Z',
               '2026-12-01T19:00:00Z',0.45,0.3,0.25),
              ('m2','Liverpool - Everton','2026-12-01T20:00:00Z',
               '2026-12-01T18:00:00Z',0.5,0.25,0.25),
              ('m3','Spurs - Wolves','2026-12-01T20:00:00Z',
               '2026-12-01T21:00:00Z',0.5,0.25,0.25),
              ('m4','City - United','2026-12-05T20:00:00Z',
               '2026-12-04T18:00:00Z',0.5,0.25,0.25);
            INSERT INTO validated_match_links VALUES ('m2',1,0,'CONFIRMED');
        """)

    def tearDown(self):
        self.conn.close()

    def test_only_past_valid_prematch_unconfirmed_predictions_enter_backlog(self):
        rows = build_backlog(self.conn, [], as_of="2026-12-04T12:00:00Z")
        self.assertEqual({r["match_id"] for r in rows}, {"m1"})
        self.assertEqual(rows[0]["prediction_snapshots"], 2)
        self.assertEqual(rows[0]["valid_prematch_snapshots"], 2)
        self.assertEqual(rows[0]["review_priority"], "NO_PROVIDER_CANDIDATE")

    def test_identity_conflicts_expose_exact_names_and_kickoffs_without_auto_join(self):
        self.conn.executemany(
            "INSERT INTO prediction_history VALUES (?,?,?,?,?,?,?)",
            [
                ("m5", "St. Louis City SC - Los Angeles FC", "2026-12-03T01:30:00Z",
                 "2026-12-03T00:30:00Z", 0.4, 0.3, 0.3),
                ("m5", "St Louis City - LAFC", "2026-12-03T01:35:00Z",
                 "2026-12-03T00:45:00Z", 0.35, 0.3, 0.35),
            ],
        )
        registry = [{
            "betclic_match_id": "m5", "candidate_id": "candidate-m5",
            "provider": "sportscore", "provider_match_id": "provider-m5",
            "provider_match": "St Louis City - LAFC",
            "provider_date": "2026-12-03T01:30:00Z", "score": "1-0",
            "home_similarity": "1.0", "away_similarity": "1.0",
            "date_delta_hours": "0", "candidate_score": "1.0",
            "validation_status": "PENDING",
        }]
        rows = build_backlog(self.conn, registry, as_of="2026-12-04T12:00:00Z")
        row = next(r for r in rows if r["match_id"] == "m5")
        self.assertEqual(row["review_priority"], "IDENTITE_PREDICTION_INCOHERENTE")
        self.assertIn("St. Louis City SC - Los Angeles FC", row["prediction_names_seen"])
        self.assertIn("St Louis City - LAFC", row["prediction_names_seen"])
        self.assertIn("2026-12-03T01:30:00+00:00", row["prediction_kickoffs_seen"])
        self.assertIn("2026-12-03T01:35:00+00:00", row["prediction_kickoffs_seen"])
        self.assertEqual(
            row["identity_conflict_reasons"],
            "MULTIPLE_MATCH_NAMES;MULTIPLE_OR_INVALID_KICKOFFS",
        )

    def test_multi_provider_agreement_is_prioritized_but_not_confirmed(self):
        candidates = [
            {
                "betclic_match_id": "m1", "candidate_id": "c1",
                "provider": "espn", "provider_match_id": "e1",
                "provider_match": "Arsenal - Chelsea", "provider_date": "2026-12-01T20:00:00Z",
                "score": "2-1", "home_similarity": "1.0", "away_similarity": "1.0",
                "date_delta_hours": "0.0", "candidate_score": "1.0",
                "validation_status": "PENDING",
            },
            {
                "betclic_match_id": "m1", "candidate_id": "c2",
                "provider": "sportscore", "provider_match_id": "s1",
                "provider_match": "Arsenal FC - Chelsea FC", "provider_date": "2026-12-01T20:05:00Z",
                "score": "2-1", "home_similarity": "1.0", "away_similarity": "1.0",
                "date_delta_hours": "0.08", "candidate_score": "0.99",
                "validation_status": "PENDING",
            },
        ]
        rows = build_backlog(self.conn, candidates, as_of="2026-12-04T12:00:00Z")
        self.assertEqual(len(rows), 2)
        self.assertEqual({r["review_priority"] for r in rows},
                         {"MULTI_SOURCE_SCORE_AGREEMENT_REVIEW"})
        self.assertTrue(all("NO_AUTOMATIC_CONFIRMATION" in r["action"] for r in rows))

    def test_multi_provider_score_conflict_is_flagged_not_resolved(self):
        candidates = [
            {
                "betclic_match_id": "m1", "candidate_id": "c1",
                "provider": "espn", "provider_match_id": "e1",
                "score": "2-1", "home_similarity": "1.0", "away_similarity": "1.0",
                "date_delta_hours": "0.0", "validation_status": "PENDING",
            },
            {
                "betclic_match_id": "m1", "candidate_id": "c2",
                "provider": "sportscore", "provider_match_id": "s1",
                "score": "1-2", "home_similarity": "1.0", "away_similarity": "1.0",
                "date_delta_hours": "0.0", "validation_status": "PENDING",
            },
        ]
        rows = build_backlog(self.conn, candidates, as_of="2026-12-04T12:00:00Z")
        self.assertEqual({r["review_priority"] for r in rows},
                         {"MULTI_SOURCE_SCORE_CONFLICT"})

    def test_single_provider_needs_external_check(self):
        candidate = {
            "betclic_match_id": "m1", "candidate_id": "c1",
            "provider": "espn", "provider_match_id": "e1",
            "score": "2-1", "home_similarity": "1.0", "away_similarity": "1.0",
            "date_delta_hours": "0.0", "validation_status": "PENDING",
        }
        rows = build_backlog(self.conn, [candidate], as_of="2026-12-04T12:00:00Z")
        self.assertEqual(rows[0]["review_priority"], "SINGLE_SOURCE_EXTERNAL_CHECK")


if __name__ == "__main__":
    unittest.main()
