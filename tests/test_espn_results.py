import unittest
from datetime import datetime, timezone
from unittest.mock import patch
from io import BytesIO
from espn_results import map_league, parse_event, months_in_window, fetch

class ESPNResultsTests(unittest.TestCase):
    def test_month_window_includes_12_month_lookback_and_wraps_year(self):
        target = datetime(2026, 1, 15, tzinfo=timezone.utc)
        self.assertEqual(
            months_in_window(target),
            [(2025, 1), (2025, 2), (2025, 3), (2025, 4), (2025, 5),
             (2025, 6), (2025, 7), (2025, 8), (2025, 9), (2025, 10),
             (2025, 11), (2025, 12), (2026, 1)],
        )

    def test_month_window_deduplicates_shared_fixture_months(self):
        target = datetime(2026, 12, 1, tzinfo=timezone.utc)
        months = months_in_window(target)
        self.assertEqual(len(months), 13)
        self.assertEqual(len(set(months)), 13)
        self.assertEqual(months[-1], (2026, 12))


    def test_fetch_uses_supported_month_parameter_not_date_range(self):
        class Response(BytesIO):
            def __enter__(self):
                return self
            def __exit__(self, *args):
                self.close()

        captured = {}
        def fake_urlopen(request, timeout):
            captured["url"] = request.full_url
            captured["timeout"] = timeout
            return Response(b'{"events": []}')

        with patch("espn_results.urllib.request.urlopen", side_effect=fake_urlopen):
            self.assertEqual(fetch("eng.1", 2025, 11), [])
        self.assertIn("dates=202511", captured["url"])
        self.assertNotIn("20251101-", captured["url"])
        self.assertEqual(captured["timeout"], 30)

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
