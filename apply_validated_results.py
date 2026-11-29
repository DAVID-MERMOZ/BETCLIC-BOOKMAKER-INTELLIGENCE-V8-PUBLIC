"""Applique les validations humaines, conserve les corrections et matérialise les liens validés."""
import csv
import json
import sqlite3
from pathlib import Path

DB = Path("data/betclic_history.db")
REGISTRY = Path("reports/match_validation_registry.csv")
EXPORT = Path("reports/validated_match_results.csv")


def _create_validation_table(conn):
    conn.execute("""
        CREATE TABLE IF NOT EXISTS validated_match_links (
            candidate_id TEXT PRIMARY KEY,
            betclic_match_id TEXT NOT NULL,
            betclic_match TEXT,
            betclic_date TEXT,
            provider TEXT NOT NULL,
            provider_match_id TEXT NOT NULL,
            provider_competition TEXT,
            provider_match TEXT,
            provider_date TEXT,
            home_score INTEGER NOT NULL,
            away_score INTEGER NOT NULL,
            validation_status TEXT NOT NULL CHECK (validation_status = 'CONFIRMED'),
            validated_by TEXT,
            validated_at TEXT,
            validation_notes TEXT,
            linked_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            UNIQUE (provider, provider_match_id)
        )
    """)
    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_validated_links_betclic
        ON validated_match_links (betclic_match_id)
    """)


def apply(db_path=DB, registry_path=REGISTRY, export_path=EXPORT):
    with registry_path.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    confirmed = [r for r in rows if r.get("validation_status") == "CONFIRMED"]
    if not confirmed:
        raise ValueError("Aucune correspondance confirmee dans le registre.")

    output_fields = [
        "candidate_id", "betclic_match_id", "betclic_match", "betclic_date",
        "provider", "provider_match_id", "provider_competition", "provider_match",
        "provider_date", "home_score", "away_score", "score", "validation_status",
        "validated_by", "validated_at", "validation_notes"
    ]
    exported = []
    inserted_links = 0
    with sqlite3.connect(db_path) as conn:
        conn.execute("BEGIN IMMEDIATE")
        _create_validation_table(conn)

        # Vérifier toutes les lignes et les identifiants avant toute écriture.
        seen_candidates = set()
        for r in confirmed:
            required = ("candidate_id", "betclic_match_id", "provider", "provider_match_id", "score")
            if any(not (r.get(k) or "").strip() for k in required):
                raise RuntimeError("Validation CONFIRMED incomplète : identifiant ou score absent.")
            if r["candidate_id"] in seen_candidates:
                raise RuntimeError(f"candidate_id duplique dans le registre : {r['candidate_id']}")
            seen_candidates.add(r["candidate_id"])
            score_row = conn.execute("""
                SELECT home_score, away_score FROM provider_results
                WHERE provider=? AND provider_match_id=?
            """, (r["provider"], r["provider_match_id"])).fetchone()
            if score_row is None:
                raise RuntimeError(f"Resultat fournisseur absent pour {r['provider']}:{r['provider_match_id']}")
            actual = f"{score_row[0]}-{score_row[1]}"
            if actual != r["score"]:
                raise RuntimeError(
                    f"Incoherence {r.get('betclic_match', r['betclic_match_id'])}: "
                    f"registre={r['score']}, DB={actual}"
                )

        # Insérer des liens audités. Un fournisseur ne peut pointer que vers un match Betclic.
        for r in confirmed:
            score_row = conn.execute("""
                SELECT home_score, away_score FROM provider_results
                WHERE provider=? AND provider_match_id=?
            """, (r["provider"], r["provider_match_id"])).fetchone()
            home_score, away_score = score_row
            score = f"{home_score}-{away_score}"
            if score != r["score"]:
                raise RuntimeError(f"Incoherence apres correction pour {r.get('betclic_match', r['betclic_match_id'])}: registre={r['score']}, DB={score}")

            existing = conn.execute("""
                SELECT betclic_match_id, provider, provider_match_id, home_score, away_score
                FROM validated_match_links WHERE candidate_id=?
            """, (r["candidate_id"],)).fetchone()
            identity = (r["betclic_match_id"], r["provider"], r["provider_match_id"], home_score, away_score)
            if existing is not None:
                if tuple(existing) != identity:
                    raise RuntimeError(f"Lien valide existant contradictoire pour {r['candidate_id']}; intervention requise.")
            else:
                try:
                    conn.execute("""
                        INSERT INTO validated_match_links (
                            candidate_id, betclic_match_id, betclic_match, betclic_date,
                            provider, provider_match_id, provider_competition, provider_match,
                            provider_date, home_score, away_score, validation_status,
                            validated_by, validated_at, validation_notes
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'CONFIRMED', ?, ?, ?)
                    """, (r["candidate_id"], r["betclic_match_id"], r.get("betclic_match", ""),
                          r.get("betclic_date", ""), r["provider"], r["provider_match_id"],
                          r.get("provider_competition", ""), r.get("provider_match", ""),
                          r.get("provider_date", ""), home_score, away_score,
                          r.get("validated_by", ""), r.get("validated_at", ""),
                          r.get("validation_notes", "")))
                    inserted_links += 1
                except sqlite3.IntegrityError as exc:
                    raise RuntimeError(
                        f"Conflit de liaison fournisseur {r['provider']}:{r['provider_match_id']}; "
                        "un contrôle humain est requis."
                    ) from exc

            exported.append({**{k: r.get(k, "") for k in output_fields},
                             "home_score": home_score, "away_score": away_score, "score": score})

        # Préparer l'export avant le commit : une erreur d'écriture annule
        # ainsi la transaction SQLite au lieu de laisser une DB modifiée sans CSV.
        export_path.parent.mkdir(parents=True, exist_ok=True)
        temp_export = export_path.with_suffix(export_path.suffix + ".tmp")
        try:
            with temp_export.open("w", newline="", encoding="utf-8-sig") as f:
                writer = csv.DictWriter(f, fieldnames=output_fields)
                writer.writeheader()
                writer.writerows(exported)
            conn.commit()
        except Exception:
            conn.rollback()
            if temp_export.exists():
                temp_export.unlink()
            raise

    # Le remplacement atomique du CSV intervient après le commit SQLite.
    # Si le remplacement échoue, le .tmp reste disponible pour récupération manuelle.
    temp_export.replace(export_path)
    print(f"LIENS VALIDES AJOUTES : {inserted_links}")
    print(f"LIENS VALIDES TOTAL : {len(exported)}")
    print(f"RESULTATS VALIDES EXPORTES : {len(exported)}")
    print(f"EXPORT : {export_path}")
    return len(exported)


if __name__ == "__main__":
    apply()
