"""Collecte API-Football prudente: calendrier, compositions et indisponibilités.

API_FOOTBALL_KEY est facultatif. Limite locale stricte: 85 requêtes par jour UTC
pour garder une marge sous le quota gratuit souvent annoncé à 100/jour.
Les données sont brutes, horodatées et ne deviennent pas des features avant validation.
"""
from __future__ import annotations
import json, os, sqlite3, urllib.parse, urllib.request, urllib.error
from collections import defaultdict
from datetime import datetime, timezone, timedelta
from pathlib import Path
from baseline_market_evaluation import parse_utc, split_teams
from match_results_report import norm as canonical_team_norm, squad_profile

DB=Path("data/betclic_history.db")
BASE="https://v3.football.api-sports.io"
DAILY_BUDGET=85
MAX_LINEUPS_PER_DAY=65

def api_get(endpoint, params, key):
    url=BASE+"/"+endpoint+"?"+urllib.parse.urlencode(params)
    req=urllib.request.Request(url,headers={"x-apisports-key":key,"Accept":"application/json"})
    with urllib.request.urlopen(req,timeout=25) as res:
        body=json.loads(res.read().decode("utf-8"))
        if body.get("errors"):
            # Le message exact permet de distinguer clé invalide, quota, endpoint
            # non autorisé et paramètres incorrects, sans jamais afficher la clé.
            details = json.dumps(body.get("errors"), ensure_ascii=False, sort_keys=True)[:700]
            raise RuntimeError(f"API provider errors: {details}")
        return body.get("response",[])

def ensure_schema(c):
    c.execute("""CREATE TABLE IF NOT EXISTS football_context_raw(
      id INTEGER PRIMARY KEY AUTOINCREMENT, provider TEXT NOT NULL,
      fixture_id TEXT NOT NULL, context_type TEXT NOT NULL,
      fetched_at TEXT NOT NULL, payload_json TEXT NOT NULL,
      UNIQUE(provider,fixture_id,context_type,fetched_at))""")
    c.execute("""CREATE TABLE IF NOT EXISTS football_context_requests(
      request_key TEXT PRIMARY KEY, request_day TEXT NOT NULL,
      endpoint TEXT NOT NULL, fetched_at TEXT NOT NULL, status TEXT NOT NULL)""")
    c.execute("""CREATE TABLE IF NOT EXISTS fixture_provider_links(
      betclic_match_id TEXT NOT NULL, provider TEXT NOT NULL, fixture_id TEXT NOT NULL,
      match_date TEXT NOT NULL, home_team TEXT NOT NULL, away_team TEXT NOT NULL,
      linked_at TEXT NOT NULL, match_method TEXT NOT NULL,
      PRIMARY KEY(betclic_match_id,provider))""")
    c.commit()

def used_today(c,day):
    return c.execute("SELECT COUNT(*) FROM football_context_requests WHERE request_day=?",(day,)).fetchone()[0]

def request_once(c,key,endpoint,params,api_key,day):
    if c.execute("SELECT 1 FROM football_context_requests WHERE request_key=?",(key,)).fetchone():
        return None
    if used_today(c,day)>=DAILY_BUDGET:
        return None
    fetched=datetime.now(timezone.utc).isoformat()
    try:
        result=api_get(endpoint,params,api_key)
        status="SUCCESS"
    except Exception as exc:
        result=[]
        status="ERROR_"+type(exc).__name__
        detail = str(exc).replace(api_key, "[REDACTED]")[:700]
        print("API-Football",endpoint,"échec:",type(exc).__name__,detail)
    c.execute("INSERT OR IGNORE INTO football_context_requests VALUES(?,?,?,?,?)",
              (key,day,endpoint,fetched,status))
    return (result,fetched,status)

def save(c,fixture_id,kind,payload,stamp):
    c.execute("""INSERT OR IGNORE INTO football_context_raw
      (provider,fixture_id,context_type,fetched_at,payload_json)
      VALUES('API_FOOTBALL',?,?,?,?)""",
      (str(fixture_id),kind,stamp,json.dumps(payload,ensure_ascii=False,separators=(",",":"))))

def run(db_path=DB):
    key=os.environ.get("API_FOOTBALL_KEY","").strip()
    if not key:
        print("API_FOOTBALL_KEY absent: module ignoré, aucune incidence sur le workflow.")
        return {"status":"SKIPPED_NO_API_KEY","requests":0}
    day=datetime.now(timezone.utc).date().isoformat()
    dates=[day,(datetime.now(timezone.utc).date()+timedelta(days=1)).isoformat()]
    with sqlite3.connect(db_path) as c:
        ensure_schema(c)
        rows=c.execute("""SELECT match_id,match_name,match_date FROM matches
          WHERE sport='football' AND COALESCE(is_live,0)=0 AND match_date IS NOT NULL""").fetchall()
        target=[]
        for mid,name,dateval in rows:
            dt=parse_utc(dateval); h,a=split_teams(name)
            if dt and dt.date().isoformat() in dates and h and a and dt>datetime.now(timezone.utc):
                target.append({"id":str(mid),"date":dt.date().isoformat(),"kickoff":dt,
                               "home":canonical_team_norm(h),"away":canonical_team_norm(a),
                               "home_profile":sorted(squad_profile(h)),
                               "away_profile":sorted(squad_profile(a))})
        fixtures=[]
        requests_before=used_today(c,day)
        for d in dates:
            res=request_once(c,"fixtures:"+d,"fixtures",{"date":d},key,day)
            if res:
                items,stamp,status=res
                fixtures.extend(items)
                for x in items:
                    fid=x.get("fixture",{}).get("id")
                    if fid is not None: save(c,fid,"FIXTURE_CALENDAR",x,stamp)
        index=defaultdict(list)
        for x in fixtures:
            try:
                fx=x["fixture"]; home_name=x["teams"]["home"]["name"]; away_name=x["teams"]["away"]["name"]
                h=canonical_team_norm(home_name); a=canonical_team_norm(away_name)
                dt=parse_utc(fx["date"])
                if dt:
                    index[(dt.date().isoformat(),h,a,
                           tuple(sorted(squad_profile(home_name))),
                           tuple(sorted(squad_profile(away_name))))].append((str(fx["id"]),dt))
            except (KeyError,TypeError): continue
        links=[]; unmatched=ambiguous=0
        for r in target:
            cand=index.get((r["date"],r["home"],r["away"],
                            tuple(r["home_profile"]),tuple(r["away_profile"])),[])
            if len(cand)==1: links.append((r,*cand[0]))
            elif len(cand)>1: ambiguous+=1
            else: unmatched+=1
        stamp=datetime.now(timezone.utc).isoformat()
        for r,fid,dt in links:
            c.execute("""INSERT OR REPLACE INTO fixture_provider_links
              VALUES(?, 'API_FOOTBALL', ?, ?, ?, ?, ?, 'EXACT_DATE_HOME_AWAY')""",
              (r["id"],fid,dt.isoformat(),r["home"],r["away"],stamp))
        # Les blessures sont collectées par date (endpoint officiel: injuries?date=).
        for d in dates:
            res=request_once(c,"injuries:"+d,"injuries",{"date":d},key,day)
            if res:
                items,ts,status=res
                for item in items:
                    fid=item.get("fixture",{}).get("id")
                    if fid is not None: save(c,fid,"INJURIES_SUSPENSIONS",item,ts)
        # Une seule collecte de compositions par fixture et par journée UTC.
        lineups_done=0
        for r,fid,dt in links:
            if lineups_done>=MAX_LINEUPS_PER_DAY or used_today(c,day)>=DAILY_BUDGET: break
            req_key="lineups:"+fid+":"+day
            res=request_once(c,req_key,"fixtures/lineups",{"fixture":fid},key,day)
            if res:
                items,ts,status=res
                for item in items: save(c,fid,"LINEUPS",item,ts)
                lineups_done+=1
        c.commit()
        total=used_today(c,day)
    result={"status":"RAW_CONTEXT_COLLECTION_COMPLETED",
      "betclic_fixtures_next_48h":len(target),"exact_links":len(links),
      "unmatched":unmatched,"ambiguous":ambiguous,"lineup_fixtures_requested":lineups_done,
      "requests_used_today":total,"daily_safety_budget":DAILY_BUDGET,
      "requests_this_run":total-requests_before}
    print("Bilan API-Football:",json.dumps(result,ensure_ascii=False))
    print("Les compositions/blessures sont archivées brutes; aucune donnée absente n'est inventée.")
    return result

if __name__=="__main__": run()
