import unittest
from espn_results import map_league, parse_event

class ESPNResultsTests(unittest.TestCase):
    def test_maps_supported_archive_competitions(self):
        self.assertEqual(map_league("UEFA Champions League"), "uefa.champions")
        self.assertEqual(map_league("Premier League"), "eng.1")
        self.assertEqual(map_league("Brazil Serie A"), "bra.1")
        self.assertIsNone(map_league("Unknown Regional Cup"))

    def test_extracts_only_completed_scored_events(self):
        event = {
            "id": "espn-123",
            "date": "2026-11-24T20:00:00Z",
            "status": {"type": {"completed": True, "state": "post"}},
            "league": {"name": "UEFA Champions League"},
            "competitions": [{"competitors": [
                {"homeAway": "home", "team": {"displayName": "Arsenal"}, "score": "1"},
                {"homeAway": "away", "team": {"displayName": "Borussia Dortmund"}, "score": "1"},
            ]}],
        }
        row = parse_event(event)
        self.assertEqual(row[:6], ("espn-123", "2026-11-24T20:00:00Z",
                                   "Arsenal", "Borussia Dortmund", 1, 1))
        event["status"]["type"]["completed"] = False
        event["status"]["type"]["state"] = "in"
        self.assertIsNone(parse_event(event))

    def test_rejects_events_without_both_final_scores(self):
        event = {
            "id": "espn-124",
            "date": "2026-11-24T20:00:00Z",
            "status": {"type": {"completed": True, "state": "post"}},
            "competitions": [{"competitors": [
                {"homeAway": "home", "team": {"displayName": "A"}, "score": "1"},
                {"homeAway": "away", "team": {"displayName": "B"}, "score": ""},
            ]}],
        }
        self.assertIsNone(parse_event(event))

if __name__ == "__main__":
    unittest.main()
