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



def _recover_export(conn, export_path):
    """Recover a committed SQLite/CSV export from a durable sidecar journal."""
    journal_path = export_path.with_suffix(export_path.suffix + ".recovery.json")
    if not journal_path.exists():
        return False
    try:
        journal = json.loads(journal_path.read_text(encoding="utf-8"))
        expected = journal["expected"]
        csv_text = journal["csv_text"]
        if not isinstance(expected, list) or not isinstance(csv_text, str):
            raise ValueError("Journal invalide")
        table = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='validated_match_links'"
        ).fetchone()
        committed = table is not None
        for item in expected:
            row = conn.execute("""
                SELECT betclic_match_id, provider, provider_match_id, home_score, away_score
                FROM validated_match_links WHERE candidate_id=?
            """, (item["candidate_id"],)).fetchone() if committed else None
            identity = (
                item["betclic_match_id"], item["provider"], item["provider_match_id"],
                item["home_score"], item["away_score"]
            )
            if row is None or tuple(row) != identity:
                committed = False
                break
        if committed:
            export_path.parent.mkdir(parents=True, exist_ok=True)
            temp = export_path.with_suffix(export_path.suffix + ".recovery.tmp")
            with temp.open("w", newline="", encoding="utf-8-sig") as stream:
                stream.write(csv_text)
                stream.flush()
                import os
                os.fsync(stream.fileno())
            temp.replace(export_path)
        # If DB transaction never committed, discard its uncommitted journal.
        journal_path.unlink()
        stale_temp = export_path.with_suffix(export_path.suffix + ".tmp")
        if stale_temp.exists():
            stale_temp.unlink()
        return committed
    except Exception as exc:
        raise RuntimeError(f"Recovery export interrompue; journal conservé: {exc}") from exc

def apply(db_path=DB, registry_path=REGISTRY, export_path=EXPORT):
    with registry_path.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    confirmed = [r for r in rows if r.get("validation_status") == "CONFIRMED"]
    if not confirmed:
        # Le pipeline doit continuer lorsque le registre ne contient encore
        # que des candidats PENDING : aucune écriture ni faux échec.
        print("AUCUNE VALIDATION HUMAINE CONFIRMEE : 0 lien applique; pipeline continue.")
        return 0

    with sqlite3.connect(db_path) as recovery_conn:
        _recover_export(recovery_conn, export_path)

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
        validated_scores = {}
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
                # Une validation humaine sourcée peut être conservée sans créer
                # artificiellement une ligne dans le cache du fournisseur.
                notes = (r.get("validation_notes") or "").strip()
                if (r.get("validated_by") != "manual_source_review"
                        or ("http://" not in notes and "https://" not in notes)):
                    raise RuntimeError(f"Resultat fournisseur absent pour {r['provider']}:{r['provider_match_id']}")
                try:
                    home_score, away_score = (int(x) for x in r["score"].split("-", 1))
                except (TypeError, ValueError):
                    raise RuntimeError(f"Score manuel invalide pour {r['candidate_id']}")
                if home_score < 0 or away_score < 0:
                    raise RuntimeError(f"Score manuel invalide pour {r['candidate_id']}")
                validated_scores[r["candidate_id"]] = (home_score, away_score)
                continue
            actual = f"{score_row[0]}-{score_row[1]}"
            validated_scores[r["candidate_id"]] = (score_row[0], score_row[1])
            if actual != r["score"]:
                raise RuntimeError(
                    f"Incoherence {r.get('betclic_match', r['betclic_match_id'])}: "
                    f"registre={r['score']}, DB={actual}"
                )

        # Insérer des liens audités. Un fournisseur ne peut pointer que vers un match Betclic.
        for r in confirmed:
            home_score, away_score = validated_scores[r["candidate_id"]]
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

        # Ecrire et synchroniser le CSV temporaire avant de journaliser.
        export_path.parent.mkdir(parents=True, exist_ok=True)
        temp_export = export_path.with_suffix(export_path.suffix + ".tmp")
        journal_path = export_path.with_suffix(export_path.suffix + ".recovery.json")
        try:
            with temp_export.open("w", newline="", encoding="utf-8-sig") as f:
                writer = csv.DictWriter(f, fieldnames=output_fields)
                writer.writeheader()
                writer.writerows(exported)
                f.flush()
                import os
                os.fsync(f.fileno())
            csv_text = temp_export.read_text(encoding="utf-8-sig")
            expected = [{
                "candidate_id": r["candidate_id"],
                "betclic_match_id": r["betclic_match_id"],
                "provider": r["provider"],
                "provider_match_id": r["provider_match_id"],
                "home_score": int(e["home_score"]),
                "away_score": int(e["away_score"]),
            } for r, e in zip(confirmed, exported)]
            journal = {"expected": expected, "csv_text": csv_text}
            journal_tmp = journal_path.with_suffix(journal_path.suffix + ".tmp")
            with journal_tmp.open("w", encoding="utf-8") as f:
                json.dump(journal, f, ensure_ascii=False, sort_keys=True)
                f.flush()
                os.fsync(f.fileno())
            journal_tmp.replace(journal_path)
            conn.commit()
        except Exception:
            conn.rollback()
            if temp_export.exists():
                temp_export.unlink()
            journal_tmp = journal_path.with_suffix(journal_path.suffix + ".tmp")
            if journal_tmp.exists():
                journal_tmp.unlink()
            # Keep a published journal: commit status may be uncertain.
            if not journal_path.exists() and temp_export.exists():
                temp_export.unlink()
            raise

    # Commit terminé; le journal permet de reconstruire le CSV si replace échoue.
    temp_export.replace(export_path)
    journal_path.unlink()
    print(f"LIENS VALIDES AJOUTES : {inserted_links}")
    print(f"LIENS VALIDES TOTAL : {len(exported)}")
    print(f"RESULTATS VALIDES EXPORTES : {len(exported)}")
    print(f"EXPORT : {export_path}")
    return len(exported)


if __name__ == "__main__":
    apply()
