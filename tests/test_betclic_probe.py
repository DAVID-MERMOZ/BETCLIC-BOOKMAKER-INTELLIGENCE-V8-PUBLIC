import unittest
from datetime import datetime, timezone
from types import SimpleNamespace

from betclic_probe import MAX_UPCOMING_MATCHES, list_upcoming_matches


class FakeClient:
    def __init__(self, pages):
        self.pages = pages
        self.offsets = []

    def get_matches(self, sport, offset=0):
        self.offsets.append(offset)
        return {"matches": self.pages.get(offset, []), "total": 0}


def item(match_id, date, live=False):
    return SimpleNamespace(
        id=match_id, name=f"Team {match_id} - Opponent",
        date=date, is_live=live
    )


class BetclicPaginationTests(unittest.TestCase):
    def test_paginates_deduplicates_and_keeps_only_future_prematch(self):
        now = datetime(2026, 11, 22, 12, tzinfo=timezone.utc)
        first_page = [
            item(1, "2026-11-22T14:00:00Z", True),
            item(2, "2026-11-22T10:00:00Z"),
            item(3, "2026-11-22T15:00:00Z"),
        ] + [item(i, "2026-11-22T09:00:00Z") for i in range(10, 47)]
        second_page = [first_page[2], item(4, "2026-11-23T15:00:00Z")]
        client = FakeClient({0: first_page, 40: second_page})

        upcoming, diagnostic = list_upcoming_matches(client, now=now)

        self.assertEqual([entry.id for entry in upcoming], [3, 4])
        self.assertEqual(client.offsets, [0, 40])
        self.assertEqual(diagnostic["live_skipped"], 1)
        self.assertEqual(diagnostic["past_skipped"], 38)
        self.assertEqual(diagnostic["unique_listings"], 41)

    def test_stops_when_api_repeats_same_page(self):
        now = datetime(2026, 11, 22, 12, tzinfo=timezone.utc)
        first_page = [item(i, "2026-11-22T09:00:00Z") for i in range(40)]
        client = FakeClient({0: first_page, 40: first_page})

        upcoming, diagnostic = list_upcoming_matches(client, now=now)

        self.assertEqual(upcoming, [])
        self.assertEqual(client.offsets, [0, 40])
        self.assertEqual(diagnostic["unique_listings"], 40)


    def test_collects_up_to_120_future_fixtures_across_three_pages(self):
        now = datetime(2026, 12, 5, 8, tzinfo=timezone.utc)
        pages = {}
        for page_number in range(3):
            start = page_number * 40 + 1
            pages[page_number * 40] = [
                item(i, "2026-12-06T15:00:00Z")
                for i in range(start, start + 40)
            ]
        # A fourth page exists but must not be requested after the 120-fixture cap.
        pages[120] = [item(i, "2026-12-07T15:00:00Z") for i in range(121, 161)]
        client = FakeClient(pages)

        upcoming, diagnostic = list_upcoming_matches(client, now=now)

        self.assertEqual(MAX_UPCOMING_MATCHES, 120)
        self.assertEqual(len(upcoming), 120)
        self.assertEqual([entry.id for entry in upcoming], list(range(1, 121)))
        self.assertEqual(client.offsets, [0, 40, 80])
        self.assertEqual(diagnostic["pages_read"], 3)


if __name__ == "__main__":
    unittest.main()
