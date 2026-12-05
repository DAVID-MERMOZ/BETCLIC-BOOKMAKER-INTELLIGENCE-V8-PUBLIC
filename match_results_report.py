"""Rapprochement candidat Betclic / Football-Data, sans liaison automatique."""
import csv
from collections import Counter, defaultdict
import re
import sqlite3
import unicodedata
from datetime import datetime, timedelta, timezone
from difflib import SequenceMatcher
from pathlib import Path

DB = Path("data/betclic_history.db")
OUT = Path("reports")
PROVIDERS = ("football-data.org", "sportscore", "espn")
TEAM_SUFFIXES = {"fc", "cf", "sc", "afc", "fk", "club", "football"}
SQUAD_MARKERS = {
    "f": "women", "fem": "women", "female": "women",
    "feminine": "women", "women": "women", "woman": "women",
    "ladies": "women",
    "u17": "youth", "u18": "youth", "u19": "youth", "u20": "youth",
    "u21": "youth", "u23": "youth",
    "reserves": "reserve", "reserve": "reserve", "ii": "reserve",
    "b": "reserve", "academy": "academy"
}
SQUAD_TOKENS = set(SQUAD_MARKERS)
TEAM_ALIASES = {
    # Alias exacts observes dans les rapprochements rejetes (pas de remplacement partiel).
    "qpr": "queens park rangers",
    "naples": "ssc napoli",
    "galatasaray": "galatasaray sk",
    "slovan bratislava": "sk slovan bratislava",
    "fenerbahce sk": "fenerbahce",
    "atletico madrid": "atletico de madrid",
    "club atletico de madrid": "atletico de madrid",
    "kyoto": "kyoto sanga",
    "western sydney": "western sydney wanderers",
    "derby": "derby county",
    "southampton": "southampton",
    "west ham": "west ham united",
    "newcastle": "newcastle united",
    "bolton": "bolton wanderers",
    "swansea": "swansea city",
    "coventry": "coventry city",
    "celta vigo": "rc celta de vigo",
    "rc lens": "racing de lens",
    "racing de lens": "racing de lens",
    "ironi kiryat shmona": "hapoel kiryat shmona",
    "araz naxcivan pfk": "araz nakhchivan",
    "roma": "as roma",
    "finlande": "finland",
    "italie": "italy",
    "islande": "iceland",
    "corinthians": "corinthians paulista",
    "feyenoord": "feyenoord rotterdam",
    # Variantes exactes relevées dans les résultats fournisseurs de la fenêtre auditée.
    "kashiwa reysol": "kashiwa reysol",
    "jef united chiba": "jef united ichihara chiba",
    "lazio": "ss lazio",
    "lecce": "us lecce",
    "elversberg": "sv 07 elversberg",
    "fribourg": "freiburg",
    "incheon united": "incheon united",
    "ulsan hyundai": "ulsan hd",
    "mb rouissat": "rouisset",
    "cardiff": "cardiff city",
    "rayo vallecano": "rayo vallecano de madrid",
    "valence": "valencia",
    "telstar": "telstar 1963",
    "zwolle": "pec zwolle",
    "samgurali tskaltubo": "samgurali tskh",
    "iberia 1999": "iberia 1999 tbilisi",
    "vitoria ba": "ec vitoria",
    "bragantino": "rb bragantino",
    "tottenham": "tottenham hotspur",
    "ipswich": "ipswich town",
    "eintracht francfort": "eintracht frankfurt",
    "hoffenheim": "tsg 1899 hoffenheim",
    "once caldas": "deportiva once caldas",
    "atletico nacional": "atletico nacional medellin",
    "servette chenois": "servette",
    "troyes": "es troyes ac",
    "nice": "ogc nice",
    "paris sg": "paris saint germain",
    "leeds": "leeds united",
    "alaves": "deportivo alaves",
    "deportivo a corogne": "rc deportivo la coruna",
    "uanl tigres": "tigres uanl",
    "america": "club america",
    "gazisehir gaziantep": "gaziantep futbol kulubu",
    "athletic bilbao": "athletic",
    "espanyol": "rcd espanyol de barcelona",
    "bayern munich": "bayern munchen",
    "cologne": "1 koln",
    "strasbourg": "rc strasbourg alsace",
    "brest": "stade brestois 29",
    "como": "como 1907",
    "cagliari": "cagliari calcio",
    "stoke": "stoke city",
    "birmingham": "birmingham city",
    "wolverhampton": "wolverhampton wanderers",
    "charlton": "charlton athletic",
    "come": "como 1907",
    "seville": "sevilla",
    "betis": "real betis balompie",
    "unam pumas": "pumas unam",
    "monterrey": "rayados de monterrey",
    "pumas u n a m": "pumas unam",
    # Alias exacts K League : les libelles courts sont ramenes au nom canonique.
    "bucheon": "bucheon 1995",
    "jeju united": "jeju sk",
    # Alias exacts issus de l'audit privé des fixtures sans candidat (02/12/2026).
    # Ils corrigent les variantes de libellés sans relâcher les seuils ni l'ordre domicile/extérieur.
    "sporting portugal": "sporting clube de portugal",
    "holywell town": "holywell",
    "penybont": "pen y bont",
    "angers": "angers sco",
    "lincoln": "lincoln city",
    "racing santander": "real racing de santander",
    "blackburn": "blackburn rovers",
    "asteras tripoli": "asteras aktor",
    "slavia prague": "sk slavia praha",
    "lille": "lille osc",
    "atletico mineiro": "ca mineiro",
    "inter milan": "internazionale milano",
    "golden arrows": "lamontville golden arrows",
    "neftchi": "neftci baku",
    "bruges": "brugge kv",
    "rc celta": "rc celta de vigo",
    "isloch": "isloch minsk",
    # Variantes exactes confirmees par l audit prive du 04/12/2026.
    # Elles corrigent les libelles fournisseurs sans assouplir les seuils.
    "real sociedad de futbol": "real sociedad",
    "remo pa": "remo",
    "corinthians sp": "corinthians paulista",
    "al wahda uae": "al wahda abu dhabi",
    # Alias exacts conservateurs issus de l'audit des 518 fixtures sans rapprochement (05/12/2026).
    # Ils ne changent ni les seuils 0.80/0.75, ni la fenêtre temporelle, ni le sens domicile/extérieur.
    "hull": "hull city",
    "brighton": "brighton hove albion",
    "brighton and hove albion": "brighton hove albion",
    "bologna": "bologna 1909",
    "udinese": "udinese calcio",
    "sassuolo": "us sassuolo calcio",
    "genoa": "genoa cfc",
    "rennes": "stade rennais",
    "milan ac": "ac milan",
    "frosinone": "frosinone calcio",
    "salzbourg": "red bull salzburg",
    "salzburg": "red bull salzburg",
    "olympiakos": "olympiacos piraeus",
    "brann bergen": "brann",
    "agf aarhus": "agf aarhus",
    "aarhus agf": "agf aarhus",
    "egnatia": "egnatia rrogozhine",
    "kf egnatia rrogozhine": "egnatia rrogozhine",
    "kuopio ps": "kups",
    "kups": "kups",
    "levy bereg kiev": "livyi bereh",
    "livyi bereh": "livyi bereh",
    "obolon kiev": "obolon kyiv",
    "obolon kyiv": "obolon kyiv",
    "zorya louhansk": "zorya luhansk",
    "zorya": "zorya luhansk",
    "brabrand": "brabrand if",
    "bahia ba": "bahia salvador ba",
    "atletico mineiro mg": "ca mineiro",
    "deportivo toluca": "toluca",
    "toluca": "toluca",
    "guadalajara chivas": "deportivo guadalajara",
    "deportivo guadalajara": "deportivo guadalajara",
    # Anciens noms officiels confirmes par les historiques des clubs (meme entite sportive).
    "hapoel katamon": "hapoel jerusalem",
    "hapoel jerusalem": "hapoel jerusalem",
    "nk publikum celje": "nk celje",
    "nk celje": "nk celje",
    # Variantes exactes confirmees par les federations/ligues et les clubs (05/12/2026).
    "dunkerque": "usl dunkerque",
    "hibernians paola": "hibernians",
    "dungannon": "dungannon swifts",
    "ballymena": "ballymena united",
    "apoel nicosie": "apoel nicosia",
    "olympiakos nicosie": "olympiakos nicosia",
    "ujpest budapest": "ujpest",
    "paksi se": "paksi",
    "epicentr dunaivtsi": "epitsentr dunayivtsi",
    "japon": "japan",
    "bresil": "brazil",
    "norvege": "norway",
    "pays de galles": "wales",
    # Exact provider variants verified against official league/federation/club match pages (05/12/2026).
    "bologne": "bologna 1909",
    "ajax amsterdam": "ajax",
    "twente": "twente enschede",
    "zalgiris kaunas": "kauno zalgiris",
    "pologne": "poland",
    "nouvelle zelande": "new zealand",
    "aek athenes": "aek athens",
    "pae aek": "aek athens",
    "neom": "neom sports",
    # Exact variants from the private 47-fixture history-gap audit; squad profiles remain separate.
    "slovenie": "slovenia",
    "irlande": "ireland",
    "ouzbekistan": "uzbekistan",
    "pays bas": "netherlands",
    "angleterre": "england",
    "afrique du sud": "south africa",
    "racing union luxembourg": "racing union luxemburg",
    "renaissance ezzmamra": "renaissance zmamra",
    "mat maghrib association tetouan": "maghrib association tetouan",
    "zalaegerszegi": "zalaegerszegi te",
    "bukovina chernovtsy": "bukovyna chernivtsi",
    "chernomorets odessa": "chornomorets odesa",
    "havre ac": "le havre ac",
    "amazulu durban": "amazulu",
    "kifisias ae": "ae kifisias",
    "zrinjski mostar": "hsk zrinjski mostar",
    "briton ferry": "briton ferry llansawel",
    "nyiregyhaza spartacus": "nyiregyhaza",
}
MAX_DATE_DELTA_HOURS = 12
MIN_CANDIDATE_SCORE = 0.75  # Seuil utile : 0.62 etait inferieur au minimum mathematique de 0.72.


# Conservative exact-token expansions for common provider abbreviations.
TEAM_TOKEN_ALIASES = {"utd": "united", "ath": "athletic"}


def _normalized_tokens(value):
    value = unicodedata.normalize("NFKD", value or "")
    value = "".join(c for c in value if not unicodedata.combining(c))
    value = value.lower().replace("&", " and ")
    value = re.sub(r"[^a-z0-9]+", " ", value)
    return [TEAM_TOKEN_ALIASES.get(token, token) for token in value.split()]


def norm(value):
    # Willem II est un nom de club: le II n'est pas ici un marqueur de réserve.
    raw_normalized = " ".join(_normalized_tokens(value))
    if raw_normalized in {"willem ii", "willem ii tilburg"}:
        return "willem tilburg"
    # Les marqueurs d'effectif sont vérifiés séparément par squad_profile.
    # Les retirer ici permet de comparer le nom du club sans confondre F. et Women.
    tokens = [
        t for t in _normalized_tokens(value)
        if t not in TEAM_SUFFIXES and t not in SQUAD_TOKENS
    ]
    normalized = " ".join(tokens)
    return TEAM_ALIASES.get(normalized, normalized)


def split_teams(match_name):
    """Sépare uniquement sur des délimiteurs entourés d'espaces."""
    text = (match_name or "").strip()
    parts = re.split(r"\s+(?:-|vs\.?|v\.?|@)\s+", text, maxsplit=1, flags=re.I)
    if len(parts) == 2 and all(p.strip() for p in parts):
        return parts[0].strip(), parts[1].strip()
    return None, None


def parse_date(value):
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except (TypeError, ValueError):
        return None


def split_historical_and_upcoming(rows, now_utc=None, grace_hours=6):
    """Separate completed-time-window gaps from live/recent/upcoming fixtures."""
    now_utc = now_utc or datetime.now(timezone.utc)
    if now_utc.tzinfo is None:
        now_utc = now_utc.replace(tzinfo=timezone.utc)
    cutoff = now_utc.astimezone(timezone.utc) - timedelta(hours=grace_hours)
    historical, upcoming_or_recent = [], []
    for row in rows:
        kickoff = parse_date(row.get("betclic_date"))
        if kickoff is not None and kickoff < cutoff:
            historical.append(row)
        else:
            # Invalid dates remain visible but are never misclassified as historical.
            upcoming_or_recent.append(row)
    return historical, upcoming_or_recent


def squad_profile(value):
    """Retourne les marqueurs d'équipe (féminine, jeunes, réserve)."""
    tokens = set(_normalized_tokens(value))
    # "Willem II" est le nom du club néerlandais, pas une équipe réserve.
    if {"willem", "ii"}.issubset(tokens):
        tokens.discard("ii")
    return {category for token, category in SQUAD_MARKERS.items() if token in tokens}


def squad_compatible(a, b):
    """Évite de rapprocher première équipe, réserve, jeunes et équipes féminines."""
    return squad_profile(a) == squad_profile(b)


def similarity(a, b):
    na, nb = norm(a), norm(b)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    return SequenceMatcher(None, na, nb).ratio()


def date_similarity(delta_hours):
    """Score temporel normalisé sur la fenêtre réellement autorisée."""
    return max(0.0, 1.0 - delta_hours / MAX_DATE_DELTA_HOURS)


def diagnostic_reason(results_in_window, squad_compatible_count,
                      team_similarity_count, candidate_count):
    """Classe la cause principale d’absence de candidat."""
    if results_in_window == 0:
        return "AUCUN_RESULTAT_FOURNISSEUR_DANS_12H"
    if squad_compatible_count == 0:
        return "PROFIL_EQUIPE_INCOMPATIBLE"
    if team_similarity_count == 0:
        return "SIMILARITE_EQUIPE_INSUFFISANTE"
    if candidate_count == 0:
        return "SCORE_CANDIDAT_SOUS_SEUIL"
    return "CANDIDAT_PRESENT"


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def load_manual_confirmed_ids(registry_path=OUT / "match_validation_registry.csv"):
    """IDs source-confirmed by review, with no unresolved score conflict."""
    registry_path = Path(registry_path)
    if not registry_path.is_file():
        return set()
    rows_by_id = defaultdict(list)
    with registry_path.open("r", newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            match_id = (row.get("betclic_match_id") or "").strip()
            if match_id:
                rows_by_id[match_id].append(row)

    confirmed = set()
    for match_id, rows in rows_by_id.items():
        source_confirmed = False
        all_scores = {
            (row.get("score") or "").strip()
            for row in rows if (row.get("score") or "").strip()
        }
        if len(all_scores) != 1:
            continue
        for row in rows:
            if (row.get("validation_status") or "").strip().upper() != "CONFIRMED":
                continue
            if (row.get("validated_by") or "").strip() != "manual_source_review":
                continue
            if not (row.get("candidate_id") or "").strip() or not (row.get("provider_match_id") or "").strip():
                continue
            if not (row.get("score") or "").strip():
                continue
            notes = str(row.get("validation_notes") or "")
            urls = re.findall(r"https?://[^\s;]+", notes)
            source_hosts = set()
            for url in urls:
                host_match = re.match(r"https?://([^/]+)", url, re.I)
                if host_match:
                    host = host_match.group(1).lower()
                    if host.startswith("www."):
                        host = host[4:]
                    source_hosts.add(host)
            if len(source_hosts) < 2 or "UNRESOLVED_SOURCE_CONFLICT" in notes:
                continue
            source_confirmed = True
            break
        if source_confirmed:
            confirmed.add(match_id)
    return confirmed


def load_non_evaluable_fixtures(registry_path=OUT / "non_evaluable_fixtures.csv"):
    """Load explicitly postponed/abandoned fixtures; never infer a final score."""
    registry_path = Path(registry_path)
    if not registry_path.is_file():
        return {}
    allowed = {"POSTPONED", "POSTPONED_UNFINISHED", "ABANDONED", "CANCELLED"}
    fixtures = {}
    with registry_path.open("r", newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            match_id = (row.get("betclic_match_id") or "").strip()
            status = (row.get("fixture_status") or "").strip().upper()
            if match_id and status in allowed:
                fixtures[match_id] = row
    return fixtures


def build_non_evaluable_report_row(match, fixture):
    """Create a report row without treating an interim score as full-time."""
    status = (fixture.get("fixture_status") or "NON_EVALUABLE").strip().upper()
    reason = (fixture.get("non_evaluable_reason") or "").strip()
    interim = (fixture.get("score_at_abandonment") or "").strip()
    detail = reason
    if interim:
        detail = (detail + "; " if detail else "") + "score au moment de l'arrêt: " + interim
    return {
        "betclic_match_id": str(match["match_id"]),
        "betclic_match": match["match_name"] or "",
        "betclic_competition": match["competition_name"] or "",
        "betclic_date": match["match_date"] or "",
        "provider": "private_status_registry",
        "provider_match_id": "",
        "provider_competition": "",
        "provider_match": "",
        "provider_date": "",
        "score": "",
        "home_similarity": "",
        "away_similarity": "",
        "date_delta_hours": "",
        "candidate_score": "",
        "rank": "",
        "decision": "NON_EVALUABLE_" + status,
        "results_in_window": 0,
        "football_data_in_window": 0,
        "sportscore_in_window": 0,
        "espn_in_window": 0,
        "squad_compatible_in_window": 0,
        "team_similarity_qualified": 0,
        "diagnostic_reason": "NON_EVALUABLE_NO_FINAL_SCORE",
        "best_rejected_provider": "private_status_registry",
        "best_rejected_match": detail,
        "best_rejected_date": "",
        "best_home_similarity": "",
        "best_away_similarity": "",
    }


def main():
    if not DB.is_file():
        raise SystemExit("Base SQLite absente.")
    with sqlite3.connect(f"file:{DB}?mode=ro", uri=True) as conn:
        conn.row_factory = sqlite3.Row
        betclic = conn.execute(
            "SELECT match_id, match_name, match_date, sport, competition_name FROM matches ORDER BY match_date"
        ).fetchall()
        results = conn.execute("""
            SELECT provider, provider_match_id, competition_code, competition_name,
                   utc_date, home_team, away_team, home_score, away_score
            FROM provider_results
            WHERE provider IN (?, ?, ?) AND status='FINISHED'
        """, PROVIDERS).fetchall()

    fields = [
        "betclic_match_id", "betclic_match", "betclic_competition", "betclic_date", "provider", "provider_match_id",
        "provider_competition", "provider_match", "provider_date", "score",
        "home_similarity", "away_similarity", "date_delta_hours",
        "candidate_score", "rank", "decision", "results_in_window",
        "football_data_in_window", "sportscore_in_window", "espn_in_window", "squad_compatible_in_window",
        "team_similarity_qualified", "diagnostic_reason", "best_rejected_provider", "best_rejected_match", "best_rejected_date", "best_home_similarity", "best_away_similarity"
    ]
    candidates, unmatched, review, non_evaluable = [], [], [], []
    manual_confirmed_ids = load_manual_confirmed_ids()
    manual_confirmed_skipped = 0
    non_evaluable_fixtures = load_non_evaluable_fixtures()
    non_evaluable_fixture_skipped = 0
    parsed_results = [(r, parse_date(r["utc_date"])) for r in results]
    parsed_results = [(r, d) for r, d in parsed_results if d is not None]

    for b in betclic:
        # Un identifiant manquant ne doit jamais devenir une fausse clé "None".
        if not b["match_id"]:
            non_evaluable.append({
                "betclic_match_id": "", "betclic_match": b["match_name"] or "",
                "betclic_competition": b["competition_name"] or "",
                "betclic_date": b["match_date"] or "", "provider": "", "provider_match_id": "",
                "provider_competition": "", "provider_match": "", "provider_date": "",
                "score": "", "home_similarity": "", "away_similarity": "",
                "date_delta_hours": "", "candidate_score": "", "rank": "",
                "decision": "IDENTIFIANT_BETCLIC_ABSENT"
            })
            continue
        # La base stocke actuellement le football ; le filtre protège contre
        # l'introduction future d'autres sports dans le rapport.
        if (b["sport"] or "").lower() != "football":
            continue
        # Une validation humaine documentée est déjà résolue; ne pas la republier
        # comme "sans candidat" simplement parce que les noms fournisseurs diffèrent.
        if str(b["match_id"]) in manual_confirmed_ids:
            manual_confirmed_skipped += 1
            continue
        non_evaluable_fixture = non_evaluable_fixtures.get(str(b["match_id"]))
        if non_evaluable_fixture:
            non_evaluable.append(build_non_evaluable_report_row(b, non_evaluable_fixture))
            non_evaluable_fixture_skipped += 1
            continue
        bh, ba = split_teams(b["match_name"])
        bd = parse_date(b["match_date"])
        if not bh or not ba or not bd:
            non_evaluable.append({
                "betclic_match_id": str(b["match_id"]), "betclic_match": b["match_name"] or "",
                "betclic_competition": b["competition_name"] or "",
                "betclic_date": b["match_date"] or "", "provider": "", "provider_match_id": "",
                "provider_competition": "", "provider_match": "", "provider_date": "",
                "score": "", "home_similarity": "", "away_similarity": "",
                "date_delta_hours": "", "candidate_score": "", "rank": "",
                "decision": "NON_EVALUABLE_FORMAT_OU_DATE"
            })
            continue

        found = []
        best_rejected = None
        results_in_window = football_data_in_window = sportscore_in_window = espn_in_window = 0
        squad_compatible_count = team_similarity_count = 0
        for r, rd in parsed_results:
            delta = abs((bd - rd).total_seconds()) / 3600
            if delta > MAX_DATE_DELTA_HOURS:
                continue
            results_in_window += 1
            if r["provider"] == "football-data.org":
                football_data_in_window += 1
            elif r["provider"] == "sportscore":
                sportscore_in_window += 1
            elif r["provider"] == "espn":
                espn_in_window += 1
            # Ne jamais confondre première équipe, réserve, jeunes ou féminin.
            if not squad_compatible(bh, r["home_team"]) or not squad_compatible(ba, r["away_team"]):
                continue
            squad_compatible_count += 1
            hs, aws = similarity(bh, r["home_team"]), similarity(ba, r["away_team"])
            rejected_key = (min(hs, aws), (hs + aws) / 2, -delta)
            if best_rejected is None or rejected_key > best_rejected[0]:
                best_rejected = (rejected_key, r, hs, aws, delta)
            # Les deux équipes doivent présenter une similarité minimale.
            if hs < 0.80 or aws < 0.80:
                continue
            team_similarity_count += 1
            date_score = date_similarity(delta)
            score = 0.45 * hs + 0.45 * aws + 0.10 * date_score
            if score >= MIN_CANDIDATE_SCORE:
                found.append((score, delta, hs, aws, r))

        reason = diagnostic_reason(
            results_in_window, squad_compatible_count,
            team_similarity_count, len(found)
        )

        found.sort(key=lambda x: (-x[0], x[1]))
        if not found:
            unmatched.append({
                "betclic_match_id": str(b["match_id"]), "betclic_match": b["match_name"] or "",
                "betclic_date": b["match_date"] or "", "provider_match_id": "",
                "provider_competition": "", "provider_match": "", "provider_date": "",
                "score": "", "home_similarity": "", "away_similarity": "",
                "date_delta_hours": "", "candidate_score": "", "rank": "",
                "decision": f"AUCUN_CANDIDAT_DANS_{MAX_DATE_DELTA_HOURS}H",
                "results_in_window": results_in_window,
                "football_data_in_window": football_data_in_window,
                "sportscore_in_window": sportscore_in_window,
                "espn_in_window": espn_in_window,
                "squad_compatible_in_window": squad_compatible_count,
                "team_similarity_qualified": team_similarity_count,
                "diagnostic_reason": reason,
                "best_rejected_provider": best_rejected[1]["provider"] if best_rejected else "",
                "best_rejected_match": (best_rejected[1]["home_team"] + " - " + best_rejected[1]["away_team"]) if best_rejected else "",
                "best_rejected_date": best_rejected[1]["utc_date"] if best_rejected else "",
                "best_home_similarity": round(best_rejected[2], 4) if best_rejected else "",
                "best_away_similarity": round(best_rejected[3], 4) if best_rejected else ""
            })
        for rank, (score, delta, hs, aws, r) in enumerate(found[:5], 1):
            if score >= 0.94 and hs >= 0.95 and aws >= 0.95 and delta <= 6:
                decision = "CANDIDAT_TRES_FORT_A_VALIDER"
            elif score >= 0.82 and hs >= 0.80 and aws >= 0.80:
                decision = "CANDIDAT_POSSIBLE_A_VALIDER"
            else:
                decision = "FAIBLE_SIMILARITE_A_CONTROLER"
            row = {
                "betclic_match_id": str(b["match_id"]), "betclic_match": b["match_name"] or "",
                "betclic_competition": b["competition_name"] or "",
                "betclic_date": b["match_date"] or "", "provider": r["provider"], "provider_match_id": str(r["provider_match_id"]),
                "provider_competition": r["competition_code"] or r["competition_name"] or "",
                "provider_match": f'{r["home_team"]} - {r["away_team"]}',
                "provider_date": r["utc_date"], "score": f'{r["home_score"]}-{r["away_score"]}',
                "home_similarity": round(hs, 4), "away_similarity": round(aws, 4),
                "date_delta_hours": round(delta, 2), "candidate_score": round(score, 4),
                "rank": rank, "decision": decision,
                "results_in_window": results_in_window,
                "football_data_in_window": football_data_in_window,
                "sportscore_in_window": sportscore_in_window,
                "espn_in_window": espn_in_window,
                "squad_compatible_in_window": squad_compatible_count,
                "team_similarity_qualified": team_similarity_count,
                "diagnostic_reason": reason,
                "best_rejected_provider": best_rejected[1]["provider"] if best_rejected else "",
                "best_rejected_match": (best_rejected[1]["home_team"] + " - " + best_rejected[1]["away_team"]) if best_rejected else "",
                "best_rejected_date": best_rejected[1]["utc_date"] if best_rejected else "",
                "best_home_similarity": round(best_rejected[2], 4) if best_rejected else "",
                "best_away_similarity": round(best_rejected[3], 4) if best_rejected else ""
            }
            candidates.append(row)
            # Tous les candidats restent à vérifier manuellement, y compris les très forts.
            review.append(row)

    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUT / "match_result_candidates.csv", candidates + unmatched + non_evaluable, fields)
    write_csv(OUT / "confirmed_matches.csv", [], fields)  # aucune liaison automatique
    write_csv(OUT / "matches_to_review.csv", review, fields)
    write_csv(OUT / "unmatched_matches.csv", unmatched, fields)
    write_csv(OUT / "non_evaluable_matches.csv", non_evaluable, fields)

    now_utc = datetime.now(timezone.utc)
    historical_unmatched, upcoming_unmatched = split_historical_and_upcoming(
        unmatched, now_utc=now_utc, grace_hours=6
    )
    historical_review, upcoming_review = split_historical_and_upcoming(
        review, now_utc=now_utc, grace_hours=6
    )
    write_csv(OUT / "historical_unmatched_matches.csv", historical_unmatched, fields)
    write_csv(OUT / "upcoming_or_recent_unmatched_matches.csv", upcoming_unmatched, fields)
    write_csv(OUT / "historical_matches_to_review.csv", historical_review, fields)
    write_csv(OUT / "upcoming_or_recent_matches_to_review.csv", upcoming_review, fields)

    competition_counts = Counter(
        (row.get("betclic_competition") or "").strip() or "UNKNOWN"
        for row in historical_unmatched
    )
    write_csv(
        OUT / "historical_unmatched_by_competition.csv",
        [{"competition_name": name, "unmatched_matches": count}
         for name, count in sorted(competition_counts.items(), key=lambda item: (-item[1], item[0]))],
        ["competition_name", "unmatched_matches"],
    )
    football_matches = [
        match for match in betclic
        if (match["sport"] or "").lower() == "football"
    ]
    total_matches = len(football_matches)
    named_competitions = sum(
        1 for match in football_matches
        if (match["competition_name"] or "").strip()
    )
    historical_cutoff = now_utc - timedelta(hours=6)
    historical_fixtures = [
        match for match in football_matches
        if (parse_date(match["match_date"]) is not None
            and parse_date(match["match_date"]) < historical_cutoff)
    ]
    historical_named_competitions = sum(
        1 for match in historical_fixtures
        if (match["competition_name"] or "").strip()
    )
    historical_summary = {
        "generated_at_utc": now_utc.isoformat(),
        "historical_cutoff_hours_after_kickoff": 6,
        "total_betclic_matches": total_matches,
        "matches_with_competition_name": named_competitions,
        "matches_missing_competition_name": total_matches - named_competitions,
        "competition_metadata_coverage_pct": round(100 * named_competitions / total_matches, 2) if total_matches else 0.0,
        "historical_betclic_matches": len(historical_fixtures),
        "historical_matches_with_competition_name": historical_named_competitions,
        "historical_matches_missing_competition_name": len(historical_fixtures) - historical_named_competitions,
        "historical_competition_metadata_coverage_pct": round(
            100 * historical_named_competitions / len(historical_fixtures), 2
        ) if historical_fixtures else 0.0,
        "manual_confirmed_skipped_current_matches": manual_confirmed_skipped,
        "non_evaluable_fixture_registry_skipped": non_evaluable_fixture_skipped,
        "historical_unmatched_matches": len(historical_unmatched),
        "upcoming_or_recent_unmatched_matches": len(upcoming_unmatched),
        "historical_candidates_to_review": len(historical_review),
        "upcoming_or_recent_candidates_to_review": len(upcoming_review),
        "historical_non_evaluable_matches": sum(
            1 for row in non_evaluable
            if (parse_date(row.get("betclic_date")) or now_utc) < now_utc - timedelta(hours=6)
        ),
        "historical_unmatched_by_competition": [
            {"competition_name": name, "unmatched_matches": count}
            for name, count in sorted(competition_counts.items(), key=lambda item: (-item[1], item[0]))
        ],
    }
    (OUT / "historical_match_recovery_summary.json").write_text(
        __import__("json").dumps(historical_summary, ensure_ascii=False, indent=2) + "\\n",
        encoding="utf-8",
    )

    print("RAPPROCHEMENT : AUCUNE LIAISON ECRITE")
    print("Matchs Betclic football avec ID :", sum(1 for b in betclic if b["match_id"] and (b["sport"] or "").lower() == "football"))
    print("Resultats Football-Data :", sum(1 for r in results if r["provider"] == "football-data.org"))
    print("Resultats SportScore :", sum(1 for r in results if r["provider"] == "sportscore"))
    print("Resultats fournisseurs total :", len(results))
    print("Lignes candidates :", len(candidates))
    print("A examiner :", len(review))
    print("Validations manuelles sourcées exclues des non-rapprochés :", manual_confirmed_skipped)
    print("Fixtures reportées non évaluables (report privé) :", non_evaluable_fixture_skipped)
    print("Sans candidat :", len(unmatched))
    print("REPARTITION DES CAUSES (sans noms de matchs) :", dict(sorted(Counter(row["diagnostic_reason"] for row in unmatched).items())))
    print("Non evaluables / ID absent :", len(non_evaluable))
    print("Identifiants Betclic absents :", sum(1 for b in betclic if not b["match_id"]))
    print("Rapports CSV :", OUT)


if __name__ == "__main__":
    main()
