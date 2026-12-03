"""Conserve les snapshots de predictions et rattache les scores confirmes.

Les scores ambigus restent en attente; un resultat deja evalue n est jamais ecrase.
"""
import csv
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

DB_PATH = Path("data/betclic_history.db")
CSV_PATH = Path("reports/team_form_predictions.csv")


def ensure_schema(conn):
    conn.execute("""
        CREATE TABLE IF NOT EXISTS prediction_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            workflow_run_id TEXT NOT NULL,
            match_id TEXT NOT NULL,
            match_name TEXT NOT NULL,
            generated_at_utc TEXT NOT NULL,
            kickoff_utc TEXT NOT NULL,
            prediction TEXT NOT NULL,
            prob_home REAL NOT NULL,
            prob_draw REAL NOT NULL,
            prob_away REAL NOT NULL,
            model_status TEXT NOT NULL,
            history_quality TEXT,
            market_status TEXT,
            market_snapshot_utc TEXT,
            market_prob_home REAL,
            market_prob_draw REAL,
            market_prob_away REAL,
            action_status TEXT,
            goal_model_status TEXT,
            lambda_home REAL,
            lambda_away REAL,
            over_1_5 REAL, under_1_5 REAL,
            over_2_5 REAL, under_2_5 REAL,
            over_3_5 REAL, under_3_5 REAL,
            btts_yes REAL, btts_no REAL,
            actual_over_1_5 INTEGER,
            actual_over_2_5 INTEGER,
            actual_over_3_5 INTEGER,
            actual_btts_yes INTEGER,
            actual_outcome TEXT,
            actual_home_score INTEGER,
            actual_away_score INTEGER,
            evaluated_at_utc TEXT,
            UNIQUE(workflow_run_id, match_id)
        )
    """)
    # Refuser proprement une migration si l'historique contient déjà des
    # doublons de clé : ne supprimer ni fusionner aucune ligne automatiquement.
    duplicates = conn.execute("""
        SELECT workflow_run_id, match_id, COUNT(*)
        FROM prediction_history
        GROUP BY workflow_run_id, match_id
        HAVING COUNT(*) > 1
        LIMIT 1
    """).fetchone()
    if duplicates:
        raise RuntimeError(
            "Migration prediction_history bloquee : doublon existant pour "
            f"workflow_run_id={duplicates[0]!r}, match_id={duplicates[1]!r}. "
            "Aucune ligne n'a ete supprimee; resoudre le doublon apres sauvegarde."
        )

    # Migration additive : couvrir toutes les colonnes utilisées par
    # persist_predictions(), pas seulement les champs du modèle de buts.
    existing = {row[1] for row in conn.execute("PRAGMA table_info(prediction_history)")}
    additions = {
        "model_raw_prob_home": "REAL",
        "model_raw_prob_draw": "REAL",
        "model_raw_prob_away": "REAL",
        "feedback_status": "TEXT",
        "feedback_calibrator_created_at_utc": "TEXT",
        "market_divergence_status": "TEXT",
        "market_divergence_calibrator_created_at_utc": "TEXT",
        "market_divergence_history_n": "INTEGER",
        "history_quality": "TEXT",
        "market_status": "TEXT",
        "market_snapshot_utc": "TEXT",
        "market_prob_home": "REAL",
        "market_prob_draw": "REAL",
        "market_prob_away": "REAL",
        "action_status": "TEXT",
        "goal_model_status": "TEXT",
        "lambda_home": "REAL",
        "lambda_away": "REAL",
        "over_1_5": "REAL", "under_1_5": "REAL",
        "over_2_5": "REAL", "under_2_5": "REAL",
        "over_3_5": "REAL", "under_3_5": "REAL",
        "btts_yes": "REAL", "btts_no": "REAL",
        "actual_over_1_5": "INTEGER",
        "actual_over_2_5": "INTEGER",
        "actual_over_3_5": "INTEGER",
        "actual_btts_yes": "INTEGER",
    }
    for name, kind in additions.items():
        if name not in existing:
            conn.execute(f"ALTER TABLE prediction_history ADD COLUMN {name} {kind}")

    # L'ancienne table ne portait pas toujours la contrainte UNIQUE du schéma
    # neuf. Cet index rend INSERT OR IGNORE réellement idempotent après migration.
    conn.execute("""
        CREATE UNIQUE INDEX IF NOT EXISTS uq_prediction_history_run_match
        ON prediction_history(workflow_run_id, match_id)
    """)
    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_prediction_history_match
        ON prediction_history(match_id, generated_at_utc)
    """)


def _float_or_none(value):
    return None if value in (None, "") else float(value)


def persist_predictions(db_path=DB_PATH, csv_path=CSV_PATH, run_id=None,
                        generated_at=None):
    csv_path = Path(csv_path)
    if not csv_path.is_file():
        print("Aucun CSV de prediction : historique non modifie.")
        return {"inserted": 0, "evaluated": 0}

    run_id = str(run_id or os.getenv("GITHUB_RUN_ID") or
                 "local-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S"))
    generated_at = generated_at or datetime.now(timezone.utc).isoformat()
    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    with sqlite3.connect(db_path) as conn:
        ensure_schema(conn)
        inserted = 0
        for row in rows:
            if not row.get("match_id") or not row.get("kickoff_utc"):
                continue
            values = (
                run_id, str(row["match_id"]), row["match_name"],
                row.get("generated_at_utc") or generated_at,
                row["kickoff_utc"], row["prediction"],
                float(row["prob_home"]), float(row["prob_draw"]),
                float(row["prob_away"]), row["model_status"],
                _float_or_none(row.get("model_raw_prob_home")),
                _float_or_none(row.get("model_raw_prob_draw")),
                _float_or_none(row.get("model_raw_prob_away")),
                row.get("feedback_status") or None,
                row.get("feedback_calibrator_created_at_utc") or None,
                row.get("market_divergence_status") or None,
                row.get("market_divergence_calibrator_created_at_utc") or None,
                int(row.get("market_divergence_history_n") or 0),
                row.get("history_quality"), row.get("market_status"),
                row.get("market_snapshot_utc") or None,
                _float_or_none(row.get("market_prob_home")),
                _float_or_none(row.get("market_prob_draw")),
                _float_or_none(row.get("market_prob_away")),
                row.get("action_status"),
                row.get("goal_model_status") or None,
                _float_or_none(row.get("lambda_home")),
                _float_or_none(row.get("lambda_away")),
                _float_or_none(row.get("over_1_5")),
                _float_or_none(row.get("under_1_5")),
                _float_or_none(row.get("over_2_5")),
                _float_or_none(row.get("under_2_5")),
                _float_or_none(row.get("over_3_5")),
                _float_or_none(row.get("under_3_5")),
                _float_or_none(row.get("btts_yes")),
                _float_or_none(row.get("btts_no")),
            )
            cursor = conn.execute("""
                INSERT OR IGNORE INTO prediction_history (
                    workflow_run_id, match_id, match_name, generated_at_utc,
                    kickoff_utc, prediction, prob_home, prob_draw, prob_away,
                    model_status, model_raw_prob_home, model_raw_prob_draw,
                    model_raw_prob_away, feedback_status, feedback_calibrator_created_at_utc,
                    market_divergence_status, market_divergence_calibrator_created_at_utc,
                    market_divergence_history_n, history_quality, market_status,
                    market_snapshot_utc, market_prob_home, market_prob_draw,
                    market_prob_away, action_status, goal_model_status,
                    lambda_home, lambda_away, over_1_5, under_1_5,
                    over_2_5, under_2_5, over_3_5, under_3_5, btts_yes, btts_no
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, values)
            inserted += cursor.rowcount

        # Ne rapproche que les liens confirmes. Si plusieurs fournisseurs
        # confirment des scores contradictoires, le match reste non evalue.
        confirmed = conn.execute("""
            SELECT betclic_match_id, MIN(home_score), MIN(away_score),
                   COUNT(DISTINCT CAST(home_score AS TEXT) || ':' ||
                                      CAST(away_score AS TEXT))
            FROM validated_match_links
            WHERE validation_status='CONFIRMED'
              AND home_score IS NOT NULL AND away_score IS NOT NULL
            GROUP BY betclic_match_id
        """).fetchall()
        evaluated = 0
        evaluated_at = datetime.now(timezone.utc).isoformat()
        for match_id, home_score, away_score, score_variants in confirmed:
            if score_variants != 1:
                continue
            outcome = ("HOME" if home_score > away_score else
                       "AWAY" if home_score < away_score else "DRAW")
            # Un resultat ne peut evaluer qu'un snapshot strictement pre-match.
            # Comparaison UTC en Python pour gerer correctement les offsets ISO-8601.
            candidates = conn.execute("""
                SELECT id, generated_at_utc, kickoff_utc
                FROM prediction_history
                WHERE match_id=? AND actual_outcome IS NULL
            """, (str(match_id),)).fetchall()
            eligible_ids = []
            for snapshot_id, generated_raw, kickoff_raw in candidates:
                try:
                    generated = datetime.fromisoformat(
                        str(generated_raw).replace("Z", "+00:00"))
                    kickoff = datetime.fromisoformat(
                        str(kickoff_raw).replace("Z", "+00:00"))
                    if generated.tzinfo is None:
                        generated = generated.replace(tzinfo=timezone.utc)
                    if kickoff.tzinfo is None:
                        kickoff = kickoff.replace(tzinfo=timezone.utc)
                    if generated.astimezone(timezone.utc) < kickoff.astimezone(timezone.utc):
                        eligible_ids.append(snapshot_id)
                except (TypeError, ValueError, OverflowError):
                    continue
            for snapshot_id in eligible_ids:
                cursor = conn.execute("""
                    UPDATE prediction_history
                    SET actual_outcome=?, actual_home_score=?, actual_away_score=?,
                        actual_over_1_5=?, actual_over_2_5=?, actual_over_3_5=?,
                        actual_btts_yes=?, evaluated_at_utc=?
                    WHERE id=? AND actual_outcome IS NULL
                """, (outcome, home_score, away_score,
                      int(home_score + away_score >= 2),
                      int(home_score + away_score >= 3),
                      int(home_score + away_score >= 4),
                      int(home_score > 0 and away_score > 0),
                      evaluated_at, snapshot_id))
                evaluated += cursor.rowcount

        total = conn.execute("SELECT COUNT(*) FROM prediction_history").fetchone()[0]
        pending = conn.execute("""
            SELECT COUNT(*) FROM prediction_history WHERE actual_outcome IS NULL
        """).fetchone()[0]

    result = {"inserted": inserted, "evaluated": evaluated,
              "total_snapshots": total, "pending_snapshots": pending}
    print("HISTORIQUE PREDICTIONS :", result)
    return result


if __name__ == "__main__":
    persist_predictions()
