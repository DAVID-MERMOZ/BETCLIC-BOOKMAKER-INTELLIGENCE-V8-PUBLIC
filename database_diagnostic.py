import sqlite3
from pathlib import Path

DB_PATH = Path("data/betclic_history.db")


def count_unmatched_betclic_links(conn):
    """Count truly orphaned links, excluding source-verified links anchored to an existing prediction.

    Some historical prediction IDs have no row in the canonical `matches`
    table. The reconciliation engine can still evaluate them through its
    direct-fixture path, but only when a manually source-verified link carries
    the exact prediction identity (ID, teams, kickoff) and source URLs.
    """
    tables = {
        row[0] for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        )
    }
    if "validated_match_links" not in tables or "matches" not in tables:
        return None, 0, None

    missing_total = conn.execute("""
        SELECT COUNT(*)
        FROM validated_match_links l
        LEFT JOIN matches m ON m.match_id = l.betclic_match_id
        WHERE m.match_id IS NULL
    """).fetchone()[0]

    required_link_columns = {
        row[1] for row in conn.execute(
            "PRAGMA table_info(validated_match_links)"
        )
    }
    prediction_columns = (
        {row[1] for row in conn.execute("PRAGMA table_info(prediction_history)")}
        if "prediction_history" in tables else set()
    )
    needed_link = {"validated_by", "validation_notes", "betclic_match", "betclic_date"}
    needed_prediction = {"match_id", "match_name", "kickoff_utc"}
    if not needed_link.issubset(required_link_columns) or not needed_prediction.issubset(prediction_columns):
        return missing_total, 0, missing_total

    manual_anchored = conn.execute("""
        SELECT COUNT(*)
        FROM validated_match_links l
        LEFT JOIN matches m ON m.match_id = l.betclic_match_id
        WHERE m.match_id IS NULL
          AND l.validation_status = 'CONFIRMED'
          AND l.validated_by = 'manual_source_review'
          AND TRIM(COALESCE(l.betclic_match, '')) <> ''
          AND TRIM(COALESCE(l.betclic_date, '')) <> ''
          AND (
              LOWER(COALESCE(l.validation_notes, '')) LIKE '%http://%'
              OR LOWER(COALESCE(l.validation_notes, '')) LIKE '%https://%'
          )
          AND EXISTS (
              SELECT 1
              FROM prediction_history ph
              WHERE CAST(ph.match_id AS TEXT) = CAST(l.betclic_match_id AS TEXT)
                AND TRIM(COALESCE(ph.match_name, '')) = TRIM(l.betclic_match)
                AND datetime(ph.kickoff_utc) = datetime(l.betclic_date)
          )
    """).fetchone()[0]
    return missing_total, manual_anchored, missing_total - manual_anchored


def main():
    link_integrity_ok = True
    if not DB_PATH.is_file():
        raise SystemExit(f"ERREUR : base introuvable : {DB_PATH}")

    uri = f"file:{DB_PATH.resolve()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)

    try:
        print("=" * 60)
        print("DIAGNOSTIC SQLITE - LECTURE SEULE")
        print("Aucune donnée ne sera modifiée ou supprimée.")
        print("=" * 60)

        integrity = conn.execute("PRAGMA integrity_check").fetchall()
        integrity_values = [row[0] for row in integrity]
        print("\n[1] INTEGRITE SQLITE")
        for value in integrity_values:
            print("-", value)

        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' "
                "AND name NOT LIKE 'sqlite_%' ORDER BY name"
            )
        }

        print("\n[2] TABLES ET VOLUMES")
        for table in sorted(tables):
            quoted = '"' + table.replace('"', '""') + '"'
            count = conn.execute(
                f"SELECT COUNT(*) FROM {quoted}"
            ).fetchone()[0]
            columns = [
                row[1] for row in conn.execute(
                    f"PRAGMA table_info({quoted})"
                )
            ]
            print(f"- {table}: {count:,} lignes")
            print("  Colonnes:", ", ".join(columns))

        print("\n[3] CONTROLES DES DONNEES")
        if "matches" in tables:
            total = conn.execute(
                "SELECT COUNT(*) FROM matches"
            ).fetchone()[0]
            empty_ids = conn.execute(
                "SELECT COUNT(*) FROM matches "
                "WHERE match_id IS NULL OR TRIM(match_id) = ''"
            ).fetchone()[0]
            print(f"- Matches sans identifiant : {empty_ids} / {total}")

        if "odds_history" in tables:
            total = conn.execute(
                "SELECT COUNT(*) FROM odds_history"
            ).fetchone()[0]
            null_required = conn.execute("""
                SELECT COUNT(*) FROM odds_history
                WHERE match_id IS NULL OR TRIM(match_id) = ''
                   OR collected_at IS NULL OR TRIM(collected_at) = ''
            """).fetchone()[0]
            invalid_odds = conn.execute("""
                SELECT COUNT(*) FROM odds_history
                WHERE odds IS NULL OR odds <= 1
            """).fetchone()[0]
            print(f"- Cotes : {total:,}")
            print(f"- Lignes sans identifiant/date : {null_required}")
            print(f"- Cotes nulles ou <= 1 : {invalid_odds}")

            # Audit explicite des marchés réellement stockés : ne pas supposer
            # que BTTS/1X2 existent uniquement parce que des cotes sont présentes.
            market_coverage = conn.execute("""
                SELECT COALESCE(NULLIF(TRIM(market_name), ''), '(VIDE)'),
                       COUNT(*), COUNT(DISTINCT match_id)
                FROM odds_history
                GROUP BY COALESCE(NULLIF(TRIM(market_name), ''), '(VIDE)')
                ORDER BY COUNT(*) DESC, 1
            """).fetchall()
            btts_markets = [
                row[0] for row in market_coverage
                if any(token in str(row[0]).casefold()
                       for token in ("btts", "both teams", "les deux equipes",
                                     "les deux équipes"))
            ]
            one_x_two_markets = [
                row[0] for row in market_coverage
                if any(token in str(row[0]).casefold()
                       for token in ("1x2", "match result", "full time result",
                                     "résultat du match", "resultat du match"))
            ]
            print("- Marchés distincts stockés :", len(market_coverage))
            print("- Marchés BTTS détectés :", btts_markets or "NON IDENTIFIÉS")
            print("- Marchés 1X2 détectés :", one_x_two_markets or "NON IDENTIFIÉS")
            print("- Couverture brute par marché (nom : lignes / matchs) :")
            for market_name, market_rows, fixture_count in market_coverage:
                print(f"  {market_name}: {market_rows:,} / {fixture_count:,}")

            date_range = conn.execute("""
                SELECT MIN(collected_at), MAX(collected_at)
                FROM odds_history
            """).fetchone()
            print(f"- Première collecte : {date_range[0]}")
            print(f"- Dernière collecte : {date_range[1]}")

            duplicate_groups = conn.execute("""
                SELECT COUNT(*) FROM (
                    SELECT match_id, market_name, selection_name,
                           odds, suspended, collected_at
                    FROM odds_history
                    GROUP BY match_id, market_name, selection_name,
                             odds, suspended, collected_at
                    HAVING COUNT(*) > 1
                )
            """).fetchone()[0]
            duplicate_rows = conn.execute("""
                SELECT COALESCE(SUM(n - 1), 0) FROM (
                    SELECT COUNT(*) AS n
                    FROM odds_history
                    GROUP BY match_id, market_name, selection_name,
                             odds, suspended, collected_at
                    HAVING COUNT(*) > 1
                )
            """).fetchone()[0]
            print(f"- Groupes de doublons exacts : {duplicate_groups}")
            print(f"- Lignes en surplus dans ces doublons : {duplicate_rows}")

            print("\\n[3B] ANALYSE DES DOUBLONS - LECTURE SEULE")
            repeat_distribution = conn.execute("""
                SELECT n, COUNT(*) AS groups_count
                FROM (
                    SELECT COUNT(*) AS n
                    FROM odds_history
                    GROUP BY match_id, market_name, selection_name,
                             odds, suspended, collected_at
                    HAVING COUNT(*) > 1
                )
                GROUP BY n
                ORDER BY n
            """).fetchall()
            print("- Répartition (nombre de copies -> groupes) :")
            if repeat_distribution:
                for copies, groups_count in repeat_distribution:
                    print(f"  {copies} copies -> {groups_count} groupes")
            else:
                print("  Aucun doublon exact.")

            null_fields = conn.execute("""
                SELECT
                    SUM(CASE WHEN market_name IS NULL THEN 1 ELSE 0 END),
                    SUM(CASE WHEN selection_name IS NULL THEN 1 ELSE 0 END)
                FROM odds_history
            """).fetchone()
            print(f"- Lignes avec market_name NULL : {null_fields[0] or 0}")
            print(f"- Lignes avec selection_name NULL : {null_fields[1] or 0}")

            same_payload_other_times = conn.execute("""
                SELECT COUNT(*) FROM (
                    SELECT match_id, market_name, selection_name,
                           odds, suspended
                    FROM odds_history
                    GROUP BY match_id, market_name, selection_name,
                             odds, suspended
                    HAVING COUNT(DISTINCT collected_at) > 1
                )
            """).fetchone()[0]
            print("- Combinaisons identiques observées à plusieurs dates : "
                  f"{same_payload_other_times}")

            print("- Détails des lignes d’exemple masqués dans les journaux publics.")

            if "matches" in tables:
                orphaned = conn.execute("""
                    SELECT COUNT(*) FROM odds_history o
                    LEFT JOIN matches m ON m.match_id = o.match_id
                    WHERE m.match_id IS NULL
                """).fetchone()[0]
                print(f"- Cotes sans match correspondant : {orphaned}")


        print("\\n[3C] CONTROLES DES LIENS DE RESULTATS VALIDES")
        if "validated_match_links" not in tables:
            print("- Table validated_match_links absente : aucun lien auditable matérialisé.")
        else:
            link_count = conn.execute(
                "SELECT COUNT(*) FROM validated_match_links"
            ).fetchone()[0]
            confirmed_count = conn.execute("""
                SELECT COUNT(*) FROM validated_match_links
                WHERE validation_status = 'CONFIRMED'
            """).fetchone()[0]
            invalid_status = conn.execute("""
                SELECT COUNT(*) FROM validated_match_links
                WHERE validation_status IS NULL OR validation_status <> 'CONFIRMED'
            """).fetchone()[0]
            duplicate_provider_links = conn.execute("""
                SELECT COUNT(*) FROM (
                    SELECT provider, provider_match_id
                    FROM validated_match_links
                    GROUP BY provider, provider_match_id
                    HAVING COUNT(*) > 1
                )
            """).fetchone()[0]
            invalid_scores = conn.execute("""
                SELECT COUNT(*) FROM validated_match_links
                WHERE home_score IS NULL OR away_score IS NULL
                   OR home_score < 0 OR away_score < 0
            """).fetchone()[0]
            print(f"- Liens matérialisés : {link_count}")
            print(f"- Liens CONFIRMED : {confirmed_count}")
            print(f"- Statuts invalides : {invalid_status}")
            print(f"- Groupes de liens fournisseur dupliqués : {duplicate_provider_links}")
            print(f"- Scores absents ou négatifs : {invalid_scores}")

            if "provider_results" in tables:
                missing_provider_total = conn.execute("""
                    SELECT COUNT(*) FROM validated_match_links l
                    LEFT JOIN provider_results p
                      ON p.provider = l.provider
                     AND p.provider_match_id = l.provider_match_id
                    WHERE p.provider_match_id IS NULL
                """).fetchone()[0]
                # Les liens manuels sourcés sont acceptés sans fabriquer une
                # ligne provider_results; seules les absences non justifiées bloquent.
                manual_source_missing = conn.execute("""
                    SELECT COUNT(*) FROM validated_match_links l
                    LEFT JOIN provider_results p
                      ON p.provider = l.provider
                     AND p.provider_match_id = l.provider_match_id
                    WHERE p.provider_match_id IS NULL
                      AND l.validated_by = 'manual_source_review'
                      AND (LOWER(COALESCE(l.validation_notes, '')) LIKE '%http://%'
                           OR LOWER(COALESCE(l.validation_notes, '')) LIKE '%https://%')
                """).fetchone()[0]
                missing_provider = missing_provider_total - manual_source_missing
                print(f"- Liens sans résultat fournisseur : {missing_provider_total}")
                print(f"- Dont validations manuelles sourcées acceptées : {manual_source_missing}")
                print(f"- Absences fournisseur non justifiées : {missing_provider}")
                score_mismatches = conn.execute("""
                    SELECT COUNT(*) FROM validated_match_links l
                    JOIN provider_results p
                      ON p.provider = l.provider
                     AND p.provider_match_id = l.provider_match_id
                    WHERE l.home_score <> p.home_score
                       OR l.away_score <> p.away_score
                """).fetchone()[0]
                print(f"- Scores lien/base fournisseur divergents : {score_mismatches}")
            else:
                missing_provider = score_mismatches = None
                print("- provider_results absente : contrôle fournisseur impossible.")

            if "matches" in tables:
                missing_betclic_total, manual_prediction_anchored, missing_betclic = (
                    count_unmatched_betclic_links(conn)
                )
                print(f"- Liens sans match canonique dans matches : {missing_betclic_total}")
                print(
                    "- Dont liens manuels sourcés ancrés à une prédiction existante : "
                    f"{manual_prediction_anchored}"
                )
                print(
                    "- Liens sans correspondance canonique ni prédiction : "
                    f"{missing_betclic}"
                )
            else:
                missing_betclic = None
                print("- matches absente : contrôle Betclic impossible.")

            failures = [invalid_status, duplicate_provider_links, invalid_scores]
            failures += [x for x in (missing_provider, score_mismatches, missing_betclic)
                         if x is not None]
            if any(failures):
                link_integrity_ok = False
                print("- ALERTE : incohérences détectées dans les liens validés.")
            else:
                print("- Contrôles de cohérence des liens : OK.")

        if "odds_alerts" in tables:
            total_alerts = conn.execute(
                "SELECT COUNT(*) FROM odds_alerts"
            ).fetchone()[0]
            print(f"- Alertes enregistrées : {total_alerts:,}")

        print("\n[4] CONCLUSION TECHNIQUE")
        if integrity_values == ["ok"] and link_integrity_ok:
            print("INTEGRITE SQLITE ET LIENS VALIDES : OK")
        else:
            print("INTEGRITE SQLITE / LIENS VALIDES : ECHEC - examiner les erreurs ci-dessus.")
            raise SystemExit(1)

        print("Diagnostic terminé. Base ouverte en lecture seule.")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
