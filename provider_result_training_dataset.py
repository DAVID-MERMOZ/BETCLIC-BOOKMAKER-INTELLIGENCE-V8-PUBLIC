"""Rapprochement conservateur des scores fournisseurs vers les fixtures Betclic.

Un résultat n'est exploitable que si les équipes domicile/extérieur, le profil
d'effectif et l'horaire identifient une seule fixture canonique. Les scores
contradictoires sont exclus. Ce module ne modifie jamais la base.
"""
from collections import defaultdict
import re
from match_results_report import norm, parse_date, similarity, squad_compatible, split_teams

MAX_DELTA_HOURS = 6
MIN_SIMILARITY = 0.95

def load_manual_validated_result_rows(conn):
    """Read only exact, source-backed manual links for canonical Betclic fixtures."""
    table = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='validated_match_links'"
    ).fetchone()
    if table is None:
        return []
    canonical = {}
    for mid, name, raw_date in conn.execute("""
        SELECT match_id, match_name, match_date FROM matches
        WHERE lower(COALESCE(sport,''))='football'
          AND match_id IS NOT NULL AND match_name IS NOT NULL AND match_date IS NOT NULL
    """):
        stamp = parse_date(raw_date)
        if mid is not None and name and stamp is not None:
            canonical[str(mid)] = (str(name), stamp, raw_date)

    rows = conn.execute("""
        SELECT candidate_id, betclic_match_id, betclic_match, betclic_date,
               provider, provider_match_id, home_score, away_score,
               validation_status, validated_by, validation_notes
        FROM validated_match_links
        WHERE validation_status='CONFIRMED' AND validated_by='manual_source_review'
    """).fetchall()
    scores_by_id = defaultdict(set)
    providers_by_id = defaultdict(set)
    for (candidate_id, raw_id, match_name, match_date, provider, provider_id,
         home_score, away_score, status, validated_by, notes) in rows:
        mid = str(raw_id or "")
        fixture = canonical.get(mid)
        if not fixture or not candidate_id or not provider_id:
            continue
        if str(match_name or "") != fixture[0]:
            continue
        if parse_date(match_date) != fixture[1]:
            continue
        urls = re.findall(r"https?://[^\\s;]+", str(notes or ""))
        if len(urls) < 2 or "UNRESOLVED_SOURCE_CONFLICT" in str(notes or ""):
            continue
        try:
            hs, aws = int(home_score), int(away_score)
        except (TypeError, ValueError, OverflowError):
            continue
        if hs < 0 or aws < 0:
            continue
        scores_by_id[mid].add((hs, aws))
        providers_by_id[mid].add("manual_source_review")

    output = []
    for mid, score_pairs in scores_by_id.items():
        # Plusieurs validations humaines contradictoires rendent le label inutilisable.
        if len(score_pairs) != 1:
            continue
        hs, aws = next(iter(score_pairs))
        name, _, raw_date = canonical[mid]
        output.append({
            "match_id": mid, "match_name": name, "match_date": raw_date,
            "home_score": hs, "away_score": aws,
            "providers": sorted(providers_by_id[mid]),
        })
    return sorted(output, key=lambda row: (str(row["match_date"]), row["match_id"]))


def load_provider_result_matches(conn):
    matches = conn.execute("""
        SELECT match_id, match_name, match_date
        FROM matches
        WHERE lower(COALESCE(sport,''))='football'
          AND match_id IS NOT NULL AND match_name IS NOT NULL AND match_date IS NOT NULL
    """).fetchall()
    providers = conn.execute("""
        SELECT provider, provider_match_id, utc_date, home_team, away_team,
               home_score, away_score, status
        FROM provider_results
        WHERE upper(status)='FINISHED'
          AND home_score IS NOT NULL AND away_score IS NOT NULL
          AND utc_date IS NOT NULL
    """).fetchall()

    canonical = []
    for mid, name, raw_date in matches:
        home, away = split_teams(name or "")
        kickoff = parse_date(raw_date)
        if home and away and kickoff:
            canonical.append((str(mid), name, raw_date, kickoff, home, away))

    # Chaque enregistrement fournisseur doit désigner une seule fixture.
    scores_by_match = defaultdict(set)
    providers_by_match = defaultdict(set)
    for provider, provider_id, raw_date, home, away, hs, aws, status in providers:
        kickoff = parse_date(raw_date)
        if not kickoff or not home or not away:
            continue
        try:
            hs, aws = int(hs), int(aws)
        except (TypeError, ValueError, OverflowError):
            continue
        if hs < 0 or aws < 0:
            continue
        candidates = set()
        for mid, name, match_date, canonical_dt, ch, ca in canonical:
            delta = abs((kickoff - canonical_dt).total_seconds()) / 3600
            if delta > MAX_DELTA_HOURS:
                continue
            if not squad_compatible(home, ch) or not squad_compatible(away, ca):
                continue
            if similarity(home, ch) < MIN_SIMILARITY or similarity(away, ca) < MIN_SIMILARITY:
                continue
            candidates.add(mid)
        if len(candidates) != 1:
            continue
        mid = next(iter(candidates))
        scores_by_match[mid].add((hs, aws))
        providers_by_match[mid].add(str(provider))

    # Les validations humaines sourcées sont ajoutées par identifiant Betclic exact,
    # sans assouplir le rapprochement fournisseur automatique.
    for manual in load_manual_validated_result_rows(conn):
        mid = manual["match_id"]
        scores_by_match[mid].add((manual["home_score"], manual["away_score"]))
        providers_by_match[mid].add("manual_source_review")

    by_id = {}
    for mid, name, raw_date, kickoff, home, away in canonical:
        scores = scores_by_match.get(mid, set())
        if len(scores) != 1:
            continue
        hs, aws = next(iter(scores))
        by_id[mid] = {
            "match_id": mid, "match_name": name, "match_date": raw_date,
            "home_score": hs, "away_score": aws,
            "providers": sorted(providers_by_match[mid]),
        }
    return sorted(by_id.values(), key=lambda row: (str(row["match_date"]), row["match_id"]))
