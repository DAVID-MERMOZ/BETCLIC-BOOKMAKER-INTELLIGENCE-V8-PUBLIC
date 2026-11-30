import csv
import json
import sqlite3

import audit_historical_recovery as audit


def _make_db(path):
    with sqlite3.connect(path) as db:
        db.executescript("""
        CREATE TABLE prediction_history (
            match_id TEXT, match_name TEXT, kickoff_utc TEXT,
            actual_outcome TEXT
        );
        CREATE TABLE matches (
            match_id TEXT, match_name TEXT, match_date TEXT, sport TEXT
        );
        CREATE TABLE provider_results (
            provider TEXT, provider_match_id TEXT, competition_code TEXT,
            competition_name TEXT, utc_date TEXT, home_team TEXT, away_team TEXT,
            home_score INTEGER, away_score INTEGER, status TEXT
        );
        CREATE TABLE validated_match_links (
            betclic_match_id TEXT, home_score INTEGER, away_score INTEGER,
            validation_status TEXT, betclic_match TEXT, betclic_date TEXT
        );
        """)
        db.execute(
            "INSERT INTO prediction_history VALUES (?, ?, ?, NULL)",
            ("old-1", "Arsenal - Chelsea", "2026-01-10T15:00:00Z"),
        )
        db.execute(
            "INSERT INTO matches VALUES (?, ?, ?, ?)",
            ("canonical-1", "Arsenal - Chelsea", "2026-01-10T15:00:00Z", "football"),
        )
        db.execute(
            "INSERT INTO provider_results VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            ("football-data.org", "provider-1", "PL", "Premier League",
             "2026-01-10T15:00:00Z", "Arsenal", "Chelsea", 2, 1, "FINISHED"),
        )


def test_audit_exports_provider_candidate_without_database_writes(tmp_path, monkeypatch):
    db_path = tmp_path / "betclic_history.db"
    out_path = tmp_path / "audit"
    _make_db(db_path)
    before = db_path.read_bytes()
    monkeypatch.setattr(audit, "DB", db_path)
    monkeypatch.setattr(audit, "OUT", out_path)

    audit.main()

    after = db_path.read_bytes()
    assert before == after
    summary = json.loads((out_path / "historical_recovery_summary.json").read_text())
    assert summary["archived_prediction_match_ids"] == 1
    assert summary["high_confidence_provider_candidates"] == 1
    assert summary["database_write_operations"] == 0

    with (out_path / "historical_recovery_candidates.csv").open(
        encoding="utf-8-sig", newline=""
    ) as f:
        rows = list(csv.DictReader(f))
    provider_rows = [r for r in rows if r["evidence_type"] == "EXTERNAL_PROVIDER_RESULT"]
    assert len(provider_rows) == 1
    assert provider_rows[0]["score"] == "2-1"
    assert provider_rows[0]["classification"] == "HIGH_CONFIDENCE_CANDIDATE_MANUAL_CHECK"
