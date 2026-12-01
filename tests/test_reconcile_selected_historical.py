import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from reconcile_selected_historical import ALLOWLIST, reconcile_selected

class SelectedReconciliationTests(unittest.TestCase):
    # Expectations follow the complete reviewed allowlist, currently ten fixtures.
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.db=Path(self.tmp.name)/"history.db"
        with sqlite3.connect(self.db) as c:
            c.executescript("""
            CREATE TABLE prediction_history (
              match_id TEXT, match_name TEXT, kickoff_utc TEXT, actual_outcome TEXT,
              actual_home_score INTEGER, actual_away_score INTEGER, actual_over_1_5 INTEGER,
              actual_over_2_5 INTEGER, actual_over_3_5 INTEGER, actual_btts_yes INTEGER,
              evaluated_at_utc TEXT);
            CREATE TABLE matches(match_id TEXT,match_name TEXT,match_date TEXT,sport TEXT);
            CREATE TABLE provider_results(provider TEXT,provider_match_id TEXT,utc_date TEXT,
              home_team TEXT,away_team TEXT,home_score INTEGER,away_score INTEGER,status TEXT);
            """)
            for aid,e in ALLOWLIST.items():
                c.execute("INSERT INTO prediction_history(match_id,match_name,kickoff_utc) VALUES(?,?,?)",
                    (aid,f'{e["home"]} - {e["away"]}',e["date"]))
                c.execute("INSERT INTO prediction_history(match_id,match_name,kickoff_utc) VALUES(?,?,?)",
                    (aid,f'{e["home"]} - {e["away"]}',e["date"]))
                c.execute("INSERT INTO matches VALUES(?,?,?,'football')",
                    ("canonical-"+aid,f'{e["home"]} - {e["away"]}',e["date"]))
                c.execute("INSERT INTO provider_results VALUES(?,?,?,?,?,?,?,'FINISHED')",
                    ("football-data.org",e["provider_id"],e["date"],e["home"],e["away"],*e["score"]))
    def tearDown(self): self.tmp.cleanup()

    def test_dry_run_is_read_only_and_scoped_to_allowlist(self):
        result=reconcile_selected(self.db)
        self.assertEqual(result["allowlisted_matches"],len(ALLOWLIST))
        self.assertEqual(result["prediction_rows_total"],2 * len(ALLOWLIST))
        self.assertEqual(result["rows_updated"],0)
        with sqlite3.connect(self.db) as c:
            self.assertEqual(c.execute("SELECT COUNT(*) FROM prediction_history WHERE actual_outcome IS NOT NULL").fetchone()[0],0)

    def test_apply_requires_explicit_approval(self):
        with patch.dict(os.environ,{},clear=True):
            with self.assertRaises(SystemExit): reconcile_selected(self.db,apply=True)

    def test_apply_updates_only_allowlisted_and_is_idempotent(self):
        with patch.dict(os.environ,{"BETCLIC_SELECTED_RECONCILIATION_APPROVED":"YES"}):
            result=reconcile_selected(self.db,apply=True)
            self.assertEqual(result["rows_updated"],2 * len(ALLOWLIST))
            again=reconcile_selected(self.db,apply=True)
            self.assertEqual(again["rows_updated"],0)
        with sqlite3.connect(self.db) as c:
            self.assertEqual(c.execute("SELECT COUNT(*) FROM prediction_history WHERE actual_outcome IS NOT NULL").fetchone()[0],2 * len(ALLOWLIST))

    def test_any_invalid_candidate_aborts_before_any_write(self):
        with sqlite3.connect(self.db) as c:
            c.execute("UPDATE provider_results SET home_score=9 WHERE provider_match_id=?",
                      (ALLOWLIST["1268170347270146"]["provider_id"],))
        with patch.dict(os.environ,{"BETCLIC_SELECTED_RECONCILIATION_APPROVED":"YES"}):
            with self.assertRaises(RuntimeError): reconcile_selected(self.db,apply=True)
        with sqlite3.connect(self.db) as c:
            self.assertEqual(c.execute("SELECT COUNT(*) FROM prediction_history WHERE actual_outcome IS NOT NULL").fetchone()[0],0)

if __name__=="__main__": unittest.main()
