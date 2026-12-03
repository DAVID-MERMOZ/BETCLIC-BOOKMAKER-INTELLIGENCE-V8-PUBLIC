import csv
import hashlib
import sqlite3
import sqlite3
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from market_divergence_learning import (
    CLASSES, apply_market_calibrator, combine_archived_and_oof_market_forecasts,
    feature_vector, fit_market_divergence_calibrator, load_completed_market_forecasts,
    load_walk_forward_market_forecasts, valid_probs,
)


class MarketDivergenceLearningTests(unittest.TestCase):
    def test_probability_validation_and_feature_shape(self):
        self.assertIsNone(valid_probs({"HOME": .7, "DRAW": .2, "AWAY": .2}))
        self.assertEqual(len(feature_vector([.5, .3, .2], [.4, .35, .25])), 6)

    def test_insufficient_paired_history_never_promotes(self):
        rows = [{
            "match_id": str(i),
            "kickoff": datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(days=i),
            "outcome": ("HOME", "DRAW", "AWAY")[i % 3],
            "model_probs": [.5, .3, .2],
            "market_probs": [.4, .35, .25],
        } for i in range(79)]
        fitted = fit_market_divergence_calibrator(rows)
        self.assertIsNone(fitted["model"])
        self.assertEqual(fitted["status"]["status"], "MARKET_DIVERGENCE_WAITING_FOR_HISTORY")

    def test_loader_requires_market_snapshot_before_prediction_and_valid_score(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "history.db"
            with sqlite3.connect(db) as conn:
                conn.execute("""CREATE TABLE prediction_history (
                    match_id TEXT, generated_at_utc TEXT, kickoff_utc TEXT,
                    market_snapshot_utc TEXT, model_raw_prob_home REAL,
                    model_raw_prob_draw REAL, model_raw_prob_away REAL,
                    market_prob_home REAL, market_prob_draw REAL, market_prob_away REAL,
                    actual_outcome TEXT, actual_home_score INTEGER,
                    actual_away_score INTEGER, market_status TEXT
                )""")
                start = datetime(2026, 1, 1, tzinfo=timezone.utc)
                conn.execute("INSERT INTO prediction_history VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (
                    "good", (start + timedelta(hours=1)).isoformat(),
                    (start + timedelta(hours=3)).isoformat(), start.isoformat(),
                    .6, .2, .2, .5, .3, .2, "HOME", 2, 0, "AVAILABLE"))
                conn.execute("INSERT INTO prediction_history VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (
                    "late-market", (start + timedelta(hours=1)).isoformat(),
                    (start + timedelta(hours=3)).isoformat(),
                    (start + timedelta(hours=2)).isoformat(),
                    .6, .2, .2, .5, .3, .2, "HOME", 2, 0, "AVAILABLE"))
                conn.execute("INSERT INTO prediction_history VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (
                    "wrong-score", (start + timedelta(hours=1)).isoformat(),
                    (start + timedelta(hours=3)).isoformat(), start.isoformat(),
                    .6, .2, .2, .5, .3, .2, "AWAY", 2, 0, "AVAILABLE"))
                conn.execute("INSERT INTO prediction_history VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (
                    "stale-market", (start + timedelta(hours=4)).isoformat(),
                    (start + timedelta(hours=5)).isoformat(), start.isoformat(),
                    .6, .2, .2, .5, .3, .2, "HOME", 2, 0, "AVAILABLE"))
            rows = load_completed_market_forecasts(db)
            self.assertEqual([r["match_id"] for r in rows], ["good"])

    def test_walk_forward_market_archive_is_loaded_and_deduplicated(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "oof.csv"
            kickoff = datetime(2026, 1, 2, 20, tzinfo=timezone.utc)
            match_id = "betclic-123"
            key = hashlib.sha256(match_id.encode("utf-8")).hexdigest()[:24]
            with path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=[
                    "match_key_hash", "kickoff_utc", "outcome", "prob_home",
                    "prob_draw", "prob_away", "base_train_n", "source",
                    "market_snapshot_utc", "market_prob_home", "market_prob_draw",
                    "market_prob_away",
                ])
                writer.writeheader()
                writer.writerow({
                    "match_key_hash": key, "kickoff_utc": kickoff.isoformat(),
                    "outcome": "HOME", "prob_home": .6, "prob_draw": .2,
                    "prob_away": .2, "base_train_n": 100,
                    "source": "TEAM_FORM_EXPANDING_WINDOW_OOF",
                    "market_snapshot_utc": (kickoff - timedelta(minutes=30)).isoformat(),
                    "market_prob_home": .5, "market_prob_draw": .3,
                    "market_prob_away": .2,
                })
                writer.writerow({"match_key_hash": "too-small", "kickoff_utc": kickoff.isoformat(),
                    "outcome": "HOME", "prob_home": .6, "prob_draw": .2, "prob_away": .2,
                    "base_train_n": 79, "source": "TEAM_FORM_EXPANDING_WINDOW_OOF",
                    "market_snapshot_utc": (kickoff - timedelta(minutes=30)).isoformat(),
                    "market_prob_home": .5, "market_prob_draw": .3, "market_prob_away": .2})
            oof = load_walk_forward_market_forecasts(path)
            self.assertEqual(len(oof), 1)
            archived = [{"match_id": match_id, "kickoff": kickoff, "outcome": "HOME",
                         "model_probs": [.55, .25, .20], "market_probs": [.5, .3, .2]}]
            merged, audit = combine_archived_and_oof_market_forecasts(archived, oof)
            self.assertEqual(len(merged), 1)
            self.assertEqual(audit["overlap_deduplicated_n"], 1)
            self.assertEqual(audit["combined_unique_n"], 1)

    def test_disabled_market_calibrator_is_identity(self):
        raw = {"HOME": .5, "DRAW": .3, "AWAY": .2}
        self.assertEqual(apply_market_calibrator(raw, None, {"model": None}), raw)

    def test_oof_market_loader_requires_snapshot_before_kickoff(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "oof.csv"
            fields = ["match_key_hash", "kickoff_utc", "outcome", "prob_home",
                      "prob_draw", "prob_away", "base_train_n", "source",
                      "market_snapshot_utc", "market_prob_home",
                      "market_prob_draw", "market_prob_away"]
            start = datetime(2026, 1, 1, tzinfo=timezone.utc)
            with path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader()
                writer.writerow({"match_key_hash":"h1","kickoff_utc":(start+timedelta(hours=3)).isoformat(),
                    "outcome":"HOME","prob_home":.6,"prob_draw":.2,"prob_away":.2,
                    "base_train_n":80,"source":"TEAM_FORM_EXPANDING_WINDOW_OOF",
                    "market_snapshot_utc":start.isoformat(),"market_prob_home":.5,
                    "market_prob_draw":.3,"market_prob_away":.2})
                writer.writerow({"match_key_hash":"h2","kickoff_utc":(start+timedelta(hours=3)).isoformat(),
                    "outcome":"HOME","prob_home":.6,"prob_draw":.2,"prob_away":.2,
                    "base_train_n":80,"source":"TEAM_FORM_EXPANDING_WINDOW_OOF",
                    "market_snapshot_utc":(start+timedelta(hours=4)).isoformat(),
                    "market_prob_home":.5,"market_prob_draw":.3,"market_prob_away":.2})
            rows = load_walk_forward_market_forecasts(path)
            self.assertEqual([r["match_id"] for r in rows], ["h1"])

    def test_archived_and_oof_market_rows_deduplicate(self):
        from datetime import datetime, timezone
        import hashlib
        stamp = datetime(2026, 1, 1, tzinfo=timezone.utc)
        canonical = "betclic-123"
        hashed = hashlib.sha256(canonical.encode()).hexdigest()[:24]
        archived = [{"match_id":canonical,"kickoff":stamp,"outcome":"HOME",
                     "model_probs":[.6,.2,.2],"market_probs":[.5,.3,.2]}]
        oof = [{"match_id":hashed,"kickoff":stamp,"outcome":"HOME",
                "model_probs":[.55,.25,.2],"market_probs":[.5,.3,.2]},
               {"match_id":"other","kickoff":stamp+timedelta(days=1),"outcome":"AWAY",
                "model_probs":[.2,.3,.5],"market_probs":[.3,.3,.4]}]
        rows, audit = combine_archived_and_oof_market_forecasts(archived,oof)
        self.assertEqual(len(rows),2)
        self.assertEqual(audit["overlap_deduplicated_n"],1)


if __name__ == "__main__":
    unittest.main()
