import csv
import sqlite3
import tempfile
import unittest
from unittest.mock import patch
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


    def test_committed_database_recovers_csv_after_replace_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            db, registry, export = self._fixture(Path(tmp))
            journal = export.with_suffix(export.suffix + ".recovery.json")
            original_replace = Path.replace

            def fail_csv_replace(source, target):
                if source.name == export.name + ".tmp" and Path(target) == export:
                    raise OSError("simulated export interruption")
                return original_replace(source, target)

            with patch.object(Path, "replace", fail_csv_replace):
                with self.assertRaisesRegex(OSError, "simulated export interruption"):
                    apply_module.apply(db, registry, export)
            self.assertTrue(journal.exists())
            self.assertFalse(export.exists())

            # Relaunch: the journal is checked against committed link identities,
            # then the CSV is reconstructed and the journal cleared.
            self.assertEqual(apply_module.apply(db, registry, export), 1)
            self.assertTrue(export.exists())
            self.assertFalse(journal.exists())
            with export.open(newline="", encoding="utf-8-sig") as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 1)

    def test_uncommitted_journal_is_discarded_on_recovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db, registry, export = self._fixture(root)
            journal = export.with_suffix(export.suffix + ".recovery.json")
            journal.write_text(
                '{"expected":[{"candidate_id":"missing","betclic_match_id":"b",'
                '"provider":"p","provider_match_id":"x","home_score":1,'
                '"away_score":0}],"csv_text":"not committed"}',
                encoding="utf-8",
            )
            with sqlite3.connect(db) as conn:
                self.assertFalse(apply_module._recover_export(conn, export))
            self.assertFalse(journal.exists())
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



    def test_accepts_independently_verified_manual_result_missing_from_provider_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db, registry, export = root/"history.db", root/"registry.csv", root/"validated.csv"
            with sqlite3.connect(db) as conn:
                conn.execute("""CREATE TABLE provider_results (
                    provider TEXT, provider_match_id TEXT, home_score INTEGER,
                    away_score INTEGER, score_json TEXT)""")
            fields = [
                "candidate_id", "betclic_match_id", "betclic_match", "betclic_date",
                "provider", "provider_match_id", "provider_competition", "provider_match",
                "provider_date", "score", "validation_status", "validated_by",
                "validated_at", "validation_notes",
            ]
            with registry.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerow({
                    "candidate_id": "manual-1", "betclic_match_id": "betclic-1",
                    "betclic_match": "Home - Away", "provider": "espn",
                    "provider_match_id": "401931998", "score": "0-0",
                    "validation_status": "CONFIRMED",
                    "validated_by": "manual_source_review",
                    "validation_notes": "Source officielle consultée: https://example.org/match",
                })
            self.assertEqual(apply_module.apply(db, registry, export), 1)
            with sqlite3.connect(db) as conn:
                link = conn.execute("""
                    SELECT home_score, away_score, validated_by
                    FROM validated_match_links WHERE candidate_id='manual-1'
                """).fetchone()
                provider_count = conn.execute("SELECT COUNT(*) FROM provider_results").fetchone()[0]
            self.assertEqual(link, (0, 0, "manual_source_review"))
            self.assertEqual(provider_count, 0)
            with export.open(newline="", encoding="utf-8-sig") as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 1)

    def test_rejects_missing_provider_result_without_manual_source_url(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db, registry, export = root/"history.db", root/"registry.csv", root/"validated.csv"
            with sqlite3.connect(db) as conn:
                conn.execute("""CREATE TABLE provider_results (
                    provider TEXT, provider_match_id TEXT, home_score INTEGER,
                    away_score INTEGER, score_json TEXT)""")
            fields = [
                "candidate_id", "betclic_match_id", "provider", "provider_match_id",
                "score", "validation_status", "validated_by", "validation_notes",
            ]
            with registry.open("w", newline="", encoding="utf-8-sig") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerow({
                    "candidate_id": "manual-2", "betclic_match_id": "betclic-2",
                    "provider": "espn", "provider_match_id": "missing",
                    "score": "1-0", "validation_status": "CONFIRMED",
                    "validated_by": "manual_source_review", "validation_notes": "",
                })
            with self.assertRaisesRegex(RuntimeError, "Resultat fournisseur absent"):
                apply_module.apply(db, registry, export)
            with sqlite3.connect(db) as conn:
                table = conn.execute("""
                    SELECT 1 FROM sqlite_master
                    WHERE type='table' AND name='validated_match_links'
                """).fetchone()
            self.assertIsNone(table)
            self.assertFalse(export.exists())

    def test_corrects_manual_seattle_score_and_preserves_existing_confirmed_link(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db, registry, export = root/"history.db", root/"registry.csv", root/"validated.csv"
            with sqlite3.connect(db) as conn:
                conn.execute("""CREATE TABLE provider_results (
                    provider TEXT, provider_match_id TEXT, home_score INTEGER,
                    away_score INTEGER, score_json TEXT,
                    PRIMARY KEY(provider, provider_match_id))""")
                conn.execute(
                    "INSERT INTO provider_results VALUES (?, ?, ?, ?, ?)",
                    ("sportscore", "vjxm8ghk4ellr6o", 3, 5, "{}"),
                )
                apply_module._create_validation_table(conn)
                conn.execute("""INSERT INTO validated_match_links (
                    candidate_id, betclic_match_id, betclic_match, betclic_date,
                    provider, provider_match_id, provider_competition, provider_match,
                    provider_date, home_score, away_score, validation_status,
                    validated_by, validated_at, validation_notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'CONFIRMED', ?, ?, ?)""", (
                    "candidate-seattle", "betclic-seattle", "Home - Away", "2026-11-22",
                    "sportscore", "vjxm8ghk4ellr6o", "MLS", "Home - Away",
                    "2026-11-22", 1, 1, "manual_source_review",
                    "2026-11-22T05:37:45Z", "Official source: https://example.org/score",
                ))
            fields = [
                "candidate_id", "betclic_match_id", "betclic_match", "betclic_date",
                "provider", "provider_match_id", "provider_competition", "provider_match",
                "provider_date", "score", "validation_status", "validated_by",
                "validated_at", "validation_notes",
            ]
            with registry.open("w", newline="", encoding="utf-8-sig") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerow({
                    "candidate_id": "candidate-seattle", "betclic_match_id": "betclic-seattle",
                    "betclic_match": "Home - Away", "betclic_date": "2026-11-22",
                    "provider": "sportscore", "provider_match_id": "vjxm8ghk4ellr6o",
                    "provider_competition": "MLS", "provider_match": "Home - Away",
                    "provider_date": "2026-11-22", "score": "1-1",
                    "validation_status": "CONFIRMED", "validated_by": "manual_source_review",
                    "validated_at": "2026-11-22T05:37:45Z",
                    "validation_notes": "Official source: https://example.org/score",
                })
            # apply() returns the number of exported confirmed rows, not new inserts.
            self.assertEqual(apply_module.apply(db, registry, export), 1)
            with sqlite3.connect(db) as conn:
                provider = conn.execute(
                    "SELECT home_score, away_score FROM provider_results"
                ).fetchone()
                correction = conn.execute("""
                    SELECT original_home_score, original_away_score,
                           corrected_home_score, corrected_away_score
                    FROM provider_result_corrections
                """).fetchone()
                link = conn.execute("""
                    SELECT home_score, away_score, validated_by
                    FROM validated_match_links WHERE candidate_id='candidate-seattle'
                """).fetchone()
                link_count = conn.execute("SELECT COUNT(*) FROM validated_match_links").fetchone()[0]
            self.assertEqual(provider, (1, 1))
            self.assertEqual(link_count, 1)
            self.assertEqual(correction, (3, 5, 1, 1))
            self.assertEqual(link, (1, 1, "manual_source_review"))
            with export.open(newline="", encoding="utf-8-sig") as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 1)


if __name__ == "__main__":
    unittest.main()
