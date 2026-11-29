import csv
import sqlite3
import tempfile
import unittest
from pathlib import Path

import apply_validated_results as apply_module


class ApplyValidatedResultsTests(unittest.TestCase):
    def _fixture(self, root, actual="2-1", confirmed="2-1", rows=None):
        db, registry, export = root / "history.db", root / "registry.csv", root / "validated.csv"
        with sqlite3.connect(db) as conn:
            conn.execute(
                "CREATE TABLE provider_results (provider TEXT, provider_match_id TEXT, "
                "home_score INTEGER, away_score INTEGER, score_json TEXT)"
            )
            home, away = map(int, actual.split("-"))
            conn.execute(
                "INSERT INTO provider_results VALUES (?, ?, ?, ?, ?)",
                ("sportscore", "provider-1", home, away, "{}"),
            )
        fields = [
            "candidate_id", "betclic_match_id", "betclic_match", "betclic_date",
            "provider", "provider_match_id", "provider_competition", "provider_match",
            "provider_date", "score", "validation_status", "validated_by",
            "validated_at", "validation_notes",
        ]
        if rows is None:
            rows = [{
                "candidate_id": "candidate-1",
                "betclic_match_id": "betclic-1",
                "betclic_match": "Home - Away",
                "betclic_date": "2026-11-29",
                "provider": "sportscore",
                "provider_match_id": "provider-1",
                "provider_match": "Home - Away",
                "provider_date": "2026-11-29",
                "score": confirmed,
                "validation_status": "CONFIRMED",
                "validated_by": "human",
                "validated_at": "2026-11-29T00:00:00Z",
            }]
        with registry.open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        return db, registry, export

    def test_mismatched_score_is_rejected_without_mutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            db, registry, export = self._fixture(Path(tmp), "3-5", "1-1")
            with self.assertRaisesRegex(RuntimeError, "Incoherence"):
                apply_module.apply(db, registry, export)
            with sqlite3.connect(db) as conn:
                row = conn.execute(
                    "SELECT home_score, away_score FROM provider_results"
                ).fetchone()
                tables = {
                    r[0] for r in conn.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'"
                    )
                }
            self.assertEqual(row, (3, 5))
            self.assertNotIn("validated_match_links", tables)
            self.assertFalse(export.exists())

    def test_matching_confirmed_result_is_linked_and_exported(self):
        with tempfile.TemporaryDirectory() as tmp:
            db, registry, export = self._fixture(Path(tmp))
            self.assertEqual(apply_module.apply(db, registry, export), 1)
            with sqlite3.connect(db) as conn:
                row = conn.execute(
                    "SELECT betclic_match_id, home_score, away_score "
                    "FROM validated_match_links"
                ).fetchone()
            self.assertEqual(row, ("betclic-1", 2, 1))
            self.assertTrue(export.exists())
            self.assertFalse(export.with_suffix(".csv.tmp").exists())

    def test_reapplying_same_confirmation_is_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            db, registry, export = self._fixture(Path(tmp))
            self.assertEqual(apply_module.apply(db, registry, export), 1)
            self.assertEqual(apply_module.apply(db, registry, export), 1)
            with sqlite3.connect(db) as conn:
                count = conn.execute(
                    "SELECT COUNT(*) FROM validated_match_links"
                ).fetchone()[0]
            self.assertEqual(count, 1)

    def test_one_provider_result_cannot_link_to_two_betclic_matches(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = [
                {
                    "candidate_id": "candidate-1",
                    "betclic_match_id": "betclic-1",
                    "provider": "sportscore",
                    "provider_match_id": "provider-1",
                    "score": "2-1",
                    "validation_status": "CONFIRMED",
                },
                {
                    "candidate_id": "candidate-2",
                    "betclic_match_id": "betclic-2",
                    "provider": "sportscore",
                    "provider_match_id": "provider-1",
                    "score": "2-1",
                    "validation_status": "CONFIRMED",
                },
            ]
            db, registry, export = self._fixture(Path(tmp), rows=rows)
            with self.assertRaisesRegex(RuntimeError, "Conflit de liaison fournisseur"):
                apply_module.apply(db, registry, export)
            with sqlite3.connect(db) as conn:
                table = conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' "
                    "AND name='validated_match_links'"
                ).fetchone()
            self.assertIsNone(table)
            self.assertFalse(export.exists())

    def test_duplicate_candidate_id_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = [
                {
                    "candidate_id": "duplicate",
                    "betclic_match_id": "betclic-1",
                    "provider": "sportscore",
                    "provider_match_id": "provider-1",
                    "score": "2-1",
                    "validation_status": "CONFIRMED",
                },
                {
                    "candidate_id": "duplicate",
                    "betclic_match_id": "betclic-2",
                    "provider": "sportscore",
                    "provider_match_id": "provider-1",
                    "score": "2-1",
                    "validation_status": "CONFIRMED",
                },
            ]
            db, registry, export = self._fixture(Path(tmp), rows=rows)
            with self.assertRaisesRegex(RuntimeError, "candidate_id duplique"):
                apply_module.apply(db, registry, export)
            with sqlite3.connect(db) as conn:
                table = conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' "
                    "AND name='validated_match_links'"
                ).fetchone()
            self.assertIsNone(table)
            self.assertFalse(export.exists())


if __name__ == "__main__":
    unittest.main()
