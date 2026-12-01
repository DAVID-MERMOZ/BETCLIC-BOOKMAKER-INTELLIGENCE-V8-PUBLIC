"""Collecte ciblée des scores ESPN pour les compétitions de l'historique Betclic.
ESPN est une source publique non officielle; aucune liaison Betclic n'est créée ici.
"""
import json, sqlite3, sys, time, urllib.parse, urllib.request
from calendar import monthrange
from datetime import datetime, timezone
from pathlib import Path

DB=Path("data/betclic_history.db")
BASE="https://site.api.espn.com/apis/site/v2/sports/soccer"
PROVIDER="espn"
LEAGUES={
 "uefa.champions":("champions league",),
 "uefa.europa":("europa league",),
 "uefa.europa.conf":("conference league",),
 "eng.1":("premier league",),
 "eng.2":("championship",),
 "esp.1":("la liga","primera division spain"),
 "ger.1":("bundesliga",),
 "ita.1":("serie a",),
 "fra.1":("ligue 1",),
 "ned.1":("eredivisie",),
 "por.1":("primeira liga","liga portugal"),
 "sco.1":("scottish premiership",),
 "usa.1":("mls","major league soccer"),
 "mex.1":("liga mx",),
 "bra.1":("brasileirao","serie a brazil","brazil serie a"),
 "arg.1":("liga profesional argentina",),
 "jpn.1":("j league","j1 league"),
 "kor.1":("k league",),
 "aus.1":("a league",),
}
def map_league(name):
 value=" ".join(str(name or "").lower().replace("-"," ").split())
 for slug,aliases in LEAGUES.items():
  if any(a in value for a in aliases):
   if slug=="ita.1" and ("brazil" in value or "brasileirao" in value): continue
   if slug=="bra.1" and "ital" in value: continue
   return slug
 return None
def parse_event(e):
 st=((e.get("status") or {}).get("type") or {})
 if not st.get("completed") and str(st.get("state","")).lower()!="post": return None
 comps=(e.get("competitions") or [{}])[0].get("competitors") or []
 h=next((x for x in comps if x.get("homeAway")=="home"),None)
 a=next((x for x in comps if x.get("homeAway")=="away"),None)
 if not h or not a or not e.get("id") or not e.get("date"): return None
 try: hs,aws=int(h.get("score")),int(a.get("score"))
 except (TypeError,ValueError): return None
 hn=(h.get("team") or {}).get("displayName"); an=(a.get("team") or {}).get("displayName")
 if not hn or not an or hs<0 or aws<0: return None
 comp=e.get("league") or {}
 return str(e["id"]),e["date"],hn,an,hs,aws,comp.get("name")
def fetch(slug,year,month):
 # ESPN a retire le support des plages dates=YYYYMMDD-YYYYMMDD
 # (HTTP 400). Le format mensuel YYYYMM reste accepte et couvre le mois.
 q=urllib.parse.urlencode({"dates":f"{year:04d}{month:02d}","limit":1000})
 req=urllib.request.Request(f"{BASE}/{slug}/scoreboard?{q}",headers={"User-Agent":"python-urllib/3.12","Accept":"application/json"})
 with urllib.request.urlopen(req,timeout=30) as res: data=json.loads(res.read().decode("utf-8"))
 return [x for e in data.get("events",[]) if (x:=parse_event(e))]
def months_in_window(target, lookback_months=12):
 """Return (year, month) from target month minus lookback through target month."""
 if lookback_months < 0:
  raise ValueError("lookback_months must be non-negative")
 end=target.year*12+target.month-1
 start=end-lookback_months
 return [(n//12,n%12+1) for n in range(start,end+1)]

def collect(db=DB, lookback_months=12):
 with sqlite3.connect(db) as c:
  fixtures=c.execute("""SELECT DISTINCT competition_name,match_date FROM matches
   WHERE lower(COALESCE(sport,''))='football' AND competition_name IS NOT NULL AND match_date IS NOT NULL""").fetchall()
 jobs=set()
 for comp,raw in fixtures:
  try:
   d=datetime.fromisoformat(str(raw).replace("Z","+00:00"))
   if d.tzinfo is None: d=d.replace(tzinfo=timezone.utc)
   d=d.astimezone(timezone.utc)
  except (TypeError,ValueError): continue
  slug=map_league(comp)
  if slug:
   jobs.update((slug,y,m) for y,m in months_in_window(d,lookback_months))
 saved=ok=failed=0; errors=[]
 for slug,y,m in sorted(jobs):
  try:
   rows=fetch(slug,y,m); stamp=datetime.now(timezone.utc).isoformat()
   with sqlite3.connect(db) as c:
    for eid,date,home,away,hs,aws,comp in rows:
     c.execute("""INSERT INTO provider_results(provider,provider_match_id,competition_code,competition_name,utc_date,status,home_team,away_team,home_score,away_score,score_json,fetched_at)
      VALUES(?,?,?,?,?,'FINISHED',?,?,?,?,?,?) ON CONFLICT(provider,provider_match_id) DO UPDATE SET
      competition_name=excluded.competition_name,utc_date=excluded.utc_date,status=excluded.status,
      home_team=excluded.home_team,away_team=excluded.away_team,home_score=excluded.home_score,
      away_score=excluded.away_score,score_json=excluded.score_json,fetched_at=excluded.fetched_at""",
      (PROVIDER,eid,slug,comp,date,home,away,hs,aws,json.dumps({"home":hs,"away":aws}),stamp))
   saved+=len(rows); ok+=1
   print(f"ESPN {slug} {y}-{m:02d}: {len(rows)} resultats")
  except Exception as ex:
   failed+=1; errors.append(f"{slug}:{y}-{m:02d}:{type(ex).__name__}")
   print(f"ESPN echec {slug} {y}-{m:02d}: {type(ex).__name__}")
  time.sleep(.5)
 with sqlite3.connect(db) as c: total=c.execute("SELECT COUNT(*) FROM provider_results WHERE provider=?",(PROVIDER,)).fetchone()[0]
 print("ESPN_RESULTS_SUMMARY",json.dumps({"provider":PROVIDER,"mapped_competition_months":len(jobs),"requests_succeeded":ok,"requests_failed":failed,"rows_upserted":saved,"total_provider_results":total,"errors":errors[:20],"matching":"NOT_PERFORMED"},ensure_ascii=False))
if __name__=="__main__":
 if not DB.is_file(): sys.exit("Base SQLite absente.")
 collect()
