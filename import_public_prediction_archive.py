"""Import forecast-only snapshots from the private archive into the private DB.

The private forecast archive is sanitized; this script imports only prediction-time fields.
It never imports result labels or private validation links. Existing private rows
are preserved through INSERT OR IGNORE on (workflow_run_id, match_id).
"""
import sqlite3
from pathlib import Path

from prediction_history import ensure_schema

ARCHIVE_DB = Path("data/betclic_prediction_learning.db")
PRIVATE_DB = Path("data/betclic_history.db")

EXCLUDED = {
    "id", "actual_outcome", "actual_home_score", "actual_away_score",
    "actual_over_1_5", "actual_over_2_5", "actual_over_3_5",
    "actual_btts_yes", "evaluated_at_utc",
}
REQUIRED = {
    "workflow_run_id", "match_id", "match_name", "generated_at_utc",
    "kickoff_utc", "prediction", "prob_home", "prob_draw", "prob_away",
    "model_status",
}


def import_snapshots(archive_db=ARCHIVE_DB, private_db=PRIVATE_DB):
    archive_db, private_db = Path(archive_db), Path(private_db)
    if not archive_db.is_file() or not private_db.is_file():
        raise FileNotFoundError("Archive privée ou base privée introuvable; import annulé.")
    with sqlite3.connect(private_db) as dst:
        ensure_schema(dst)
        dst.execute("ATTACH DATABASE ? AS public_archive", (str(archive_db.resolve()),))
        tables = {r[0] for r in dst.execute(
            "SELECT name FROM public_archive.sqlite_master WHERE type='table'")}
        if "prediction_history" not in tables:
            raise RuntimeError("Archive publique sans table prediction_history.")
        source_cols = {r[1] for r in dst.execute(
            "PRAGMA public_archive.table_info(prediction_history)")}
        target_cols = {r[1] for r in dst.execute(
            "PRAGMA main.table_info(prediction_history)")}
        missing = REQUIRED - source_cols
        if missing:
            raise RuntimeError("Colonnes obligatoires absentes de l'archive: " + ", ".join(sorted(missing)))
        shared = sorted((source_cols & target_cols) - EXCLUDED)
        if not REQUIRED.issubset(shared):
            raise RuntimeError("Schéma cible incompatible; aucune ligne importée.")
        before = dst.execute("SELECT COUNT(*) FROM main.prediction_history").fetchone()[0]
        cols = ", ".join('"' + c.replace('"', '""') + '"' for c in shared)
        dst.execute(
            f"INSERT OR IGNORE INTO main.prediction_history ({cols}) "
            f"SELECT {cols} FROM public_archive.prediction_history"
        )
        inserted = dst.execute("SELECT changes()").fetchone()[0]
        # Le CSV source est l’autorité pour generated_at_utc. Corriger les
        # horodatages précédemment importés depuis l’heure d’exécution, sans
        # toucher aux résultats privés déjà vérifiés.
        dst.execute("""
            UPDATE main.prediction_history AS target
            SET generated_at_utc=(
                SELECT source.generated_at_utc
                FROM public_archive.prediction_history AS source
                WHERE source.workflow_run_id=target.workflow_run_id
                  AND source.match_id=target.match_id
            )
            WHERE EXISTS (
                SELECT 1 FROM public_archive.prediction_history AS source
                WHERE source.workflow_run_id=target.workflow_run_id
                  AND source.match_id=target.match_id
                  AND source.generated_at_utc IS NOT NULL
                  AND source.generated_at_utc<>target.generated_at_utc
                  AND source.model_raw_prob_home IS NOT NULL
                  AND source.model_raw_prob_draw IS NOT NULL
                  AND source.model_raw_prob_away IS NOT NULL
            )
        """)
        total = dst.execute("SELECT COUNT(*) FROM main.prediction_history").fetchone()[0]
        imported = dst.execute(
            "SELECT COUNT(*) FROM main.prediction_history WHERE workflow_run_id IN "
            "(SELECT workflow_run_id FROM public_archive.prediction_history)"
        ).fetchone()[0]
        dst.commit()
        dst.execute("DETACH DATABASE public_archive")
    result = {"inserted": inserted, "private_total": total,
              "archive_run_rows_present": imported,
              "previous_private_total": before,
              "result_fields_imported": False}
    print("IMPORT ARCHIVE PRE-MATCH -> BASE PRIVEE :", result)
    return result


if __name__ == "__main__":
    import_snapshots()
