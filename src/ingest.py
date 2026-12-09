"""Ingest from free public sources (no API keys, no .env) -> data/matches.csv, players.csv, meta.json.

  ESPN scoreboard/summary   fixtures, results, box scores (PL, La Liga, Champions League)
  FPL bootstrap/live        exact Premier League gameweek player stats
  football-data.co.uk       six seasons of PL + La Liga results (shots on target) for training
  ClubElo                   club strength; if unreachable, ratings are computed from the results instead

Every request sends a browser-like User-Agent and is cached in data/cache/.
Run: python -m src.ingest [--demo]     (--demo = offline synthetic data, the only place fake data exists)
"""
import argparse, difflib, hashlib, io, json, re, sys, time, unicodedata, zlib
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
CACHE = DATA / "cache"
UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
ESPN = "https://site.api.espn.com/apis/site/v2/sports/soccer/"
FPL = "https://fantasy.premierleague.com/api/"
SLUG = {"PL": "eng.1", "PD": "esp.1", "CL": "uefa.champions"}
DAY, HOUR = 86400, 3600
# Tokens dropped before comparing club names ("Real Madrid CF" == "Real Madrid").
STOP = {"fc", "cf", "afc", "cd", "ud", "sd", "rcd", "ac", "as", "ssc", "sl", "sk", "fk", "bc", "kv", "ca", "sc", "club", "de"}
PLAYER_COLS = ["league", "date", "player", "team", "team_name", "pos", "minutes", "goals", "assists", "shots", "sot",
               "xg", "xa", "clean_sheet", "bonus", "ict"]


# ---------------------------------------------------------------- team names
# Every source spells clubs differently (ESPN "Manchester United", FPL "Man Utd", co.uk "Man United").
# norm() strips noise, data/team_map.csv holds the exceptions, and the canonical key is ClubElo's spelling
# so the Elo join needs no extra mapping.
def norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]", "", " ".join(w for w in re.findall(r"[a-z0-9]+", s) if w not in STOP))


_MAP = {norm(a): norm(c) for a, c in pd.read_csv(DATA / "team_map.csv").values}
KNOWN = set(_MAP.values())


def key(name):
    n = norm(name)
    return _MAP.get(n, n)


def canon(name):
    """key() plus a strict fuzzy fallback against every club name seen so far (logged, never silent)."""
    k = key(name)
    if k not in KNOWN:
        close = difflib.get_close_matches(k, KNOWN, 1, 0.88)
        if close:
            print(f"  team-map: fuzzy-matched {name!r} -> {close[0]!r}; add it to data/team_map.csv", file=sys.stderr)
            return close[0]
    return k


# ---------------------------------------------------------------- cached HTTP
def fetch(url, ttl=None, retries=3):
    """GET with a browser User-Agent and a disk cache. ttl=None caches forever; a stale copy beats failing."""
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / (hashlib.sha1(url.encode()).hexdigest()[:20] + ".txt")
    if f.exists() and (ttl is None or time.time() - f.stat().st_mtime < ttl):
        return f.read_text(encoding="utf-8")
    err = None
    for i in range(retries):
        try:
            r = requests.get(url, headers={"User-Agent": UA, "Accept": "application/json,text/csv,*/*"}, timeout=40)
            if r.status_code == 200:
                text = r.content.decode("utf-8-sig", errors="replace")
                f.write_text(text, encoding="utf-8")
                return text
            err = f"HTTP {r.status_code}"
            if r.status_code in (400, 403, 404):
                break  # retrying will not help
        except requests.RequestException as e:
            err = type(e).__name__
        time.sleep(2 ** i)
    if f.exists():
        print(f"  using stale cache for {url} ({err})", file=sys.stderr)
        return f.read_text(encoding="utf-8")
    raise RuntimeError(f"{url}: {err}")


def get_json(url, **kw):
    return json.loads(fetch(url, **kw))


# ---------------------------------------------------------------- ESPN: fixtures, results, box scores
def espn_matches(today):
    """Past 10 + next 14 days for every competition. ESPN rejects multi-day ranges, so one call per day."""
    rows = []
    for code, slug in SLUG.items():
        for k in range(-10, 15):
            d = today + timedelta(days=k)
            ttl = DAY if k < -2 else HOUR  # old days are settled; recent/future days can still change
            for e in get_json(f"{ESPN}{slug}/scoreboard?dates={d:%Y%m%d}", ttl=ttl).get("events", []):
                c = e["competitions"][0]
                st = c["status"]["type"]
                if not (st.get("completed") or st.get("state") == "pre"):
                    continue  # skip live, postponed and abandoned matches
                t = {x["homeAway"]: x for x in c["competitors"]}
                done = bool(st.get("completed"))
                rows.append(dict(date=pd.Timestamp(e["date"]).tz_convert(None).normalize(), league=code, eid=e["id"],
                                 home_name=t["home"]["team"]["displayName"], away_name=t["away"]["team"]["displayName"],
                                 hg=int(t["home"]["score"]) if done else np.nan, ag=int(t["away"]["score"]) if done else np.nan))
            time.sleep(.05)
    return pd.DataFrame(rows).drop_duplicates("eid")


def pos_of(abbr):
    a = (abbr or "").upper()
    if a == "G": return "GK"
    if a in {"CD", "CD-L", "CD-R", "LB", "RB", "LWB", "RWB", "SW", "D"}: return "DF"
    if "M" in a: return "MF"
    if a in {"F", "CF", "CF-L", "CF-R", "LF", "RF", "ST", "SS"}: return "FW"
    return None  # bench players come back as "SUB" with no real position


def espn_players(ev, today, leagues):
    """Real scorers, assist providers, minutes, shots and clean sheets from each finished match's box score."""
    rows = []
    for e in ev[ev.league.isin(leagues) & ev.hg.notna() & (ev.date > pd.Timestamp(today - timedelta(days=8)))].itertuples():
        j = get_json(f"{ESPN}{SLUG[e.league]}/summary?event={e.eid}", ttl=None)  # finished matches never change
        minute = {"in": {}, "out": {}}
        for k in j.get("keyEvents", []):
            if k["type"]["type"] == "substitution" and len(k.get("participants", [])) == 2:
                m = re.match(r"\d+", k["clock"]["displayValue"])
                if m:  # "X replaces Y": first participant comes on, second goes off
                    minute["in"][k["participants"][0]["athlete"]["displayName"]] = int(m.group())
                    minute["out"][k["participants"][1]["athlete"]["displayName"]] = int(m.group())
        score = {r["homeAway"]: int(float(r.get("score", 0) or 0)) for r in j["header"]["competitions"][0]["competitors"]}
        for t in j["rosters"]:
            conceded = score["away" if t["homeAway"] == "home" else "home"]
            for p in t["roster"]:
                name = p["athlete"]["displayName"]
                if not (p.get("starter") or p.get("subbedIn")):
                    continue  # unused substitute
                s = {x["name"]: x["value"] for x in p.get("stats", [])}
                mins = (minute["out"].get(name, 90) if p.get("starter") else 90 - minute["in"].get(name, 90))
                pos = pos_of(p["position"]["abbreviation"]) if p.get("starter") else None
                cs = int(conceded == 0 and pos in ("GK", "DF") and mins >= 60)
                row = dict(league=e.league, date=e.date, player=name, team=canon(t["team"]["displayName"]), team_name=t["team"]["displayName"],
                           pos=pos, minutes=mins, goals=s.get("totalGoals", 0), assists=s.get("goalAssists", 0), shots=s.get("totalShots"),
                           sot=s.get("shotsOnTarget"), xg=None, xa=None, clean_sheet=cs, bonus=None, ict=None)
                if row["goals"] + row["assists"] + (row["sot"] or 0) + cs > 0:
                    rows.append(row)
    return pd.DataFrame(rows, columns=PLAYER_COLS)


# ---------------------------------------------------------------- FPL: exact Premier League gameweek stats
def fpl_players():
    bs = get_json(FPL + "bootstrap-static/", ttl=HOUR)
    ev = next((e for e in bs["events"] if e["is_current"]), None) or max((e for e in bs["events"] if e["finished"]), key=lambda e: e["id"])
    gw = ev["id"]
    live = get_json(f"{FPL}event/{gw}/live/", ttl=HOUR)["elements"]
    fx = {f["id"]: f for f in get_json(f"{FPL}fixtures/?event={gw}", ttl=HOUR)}
    teams, people = {t["id"]: t["name"] for t in bs["teams"]}, {p["id"]: p for p in bs["elements"]}
    pos, rows = {1: "GK", 2: "DF", 3: "MF", 4: "FW"}, []
    for x in live:
        s, p = x["stats"], people[x["id"]]
        f = fx.get(x["explain"][-1]["fixture"]) if x["explain"] else None
        if not s["minutes"] or f is None or not f["started"]:
            continue
        P = pos[p["element_type"]]
        cs = int(bool(s["clean_sheets"]) and P in ("GK", "DF"))  # FPL also credits midfielders; we only value GK/DF
        if s["goals_scored"] + s["assists"] + s["bonus"] + cs == 0:
            continue
        wn = p["web_name"].split(".")[-1].strip()  # "B.Fernandes" -> "Fernandes"
        name = wn if " " in wn else f"{p['first_name'].split()[0]} {wn}"
        rows.append(dict(league="PL", date=pd.Timestamp(f["kickoff_time"]).tz_convert(None).normalize(), player=name,
                         team=canon(teams[p["team"]]), team_name=teams[p["team"]], pos=P, minutes=s["minutes"],
                         goals=s["goals_scored"], assists=s["assists"], shots=None, sot=None, xg=None, xa=None,
                         clean_sheet=cs, bonus=s["bonus"], ict=float(s["ict_index"])))
    print(f"  FPL gameweek {gw}: {len(rows)} contributing players", file=sys.stderr)
    return pd.DataFrame(rows, columns=PLAYER_COLS)


# ---------------------------------------------------------------- history + ratings
def fd_uk(div, year):
    """One season of football-data.co.uk results (has shots on target, which ESPN's scoreboard lacks)."""
    ttl = 6 * HOUR if year >= date.today().year - (date.today().month < 8) else 7 * DAY
    d = pd.read_csv(io.StringIO(fetch(f"https://football-data.co.uk/mmz4281/{year % 100:02d}{(year + 1) % 100:02d}/{div}.csv", ttl=ttl)))
    d = d.dropna(subset=["Date", "FTHG", "FTAG"])
    return pd.DataFrame(dict(date=pd.to_datetime(d.Date, dayfirst=True), league={"E0": "PL", "SP1": "PD"}.get(div, "OT"),
                             home_name=d.HomeTeam, away_name=d.AwayTeam, hg=d.FTHG, ag=d.FTAG, hst=d.get("HST"), ast=d.get("AST")))


def clubelo_table(keys, start, today):
    """Weekly ClubElo snapshots (one CSV = every club). Raises if ClubElo is unreachable."""
    fetch(f"http://api.clubelo.com/{today:%Y-%m-%d}", ttl=DAY, retries=1)  # probe first: fail fast
    out = []
    for d in pd.date_range(start - pd.Timedelta(days=7), pd.Timestamp(today), freq="W-MON"):
        s = pd.read_csv(io.StringIO(fetch(f"http://api.clubelo.com/{d:%Y-%m-%d}", ttl=None if d < pd.Timestamp(today) - pd.Timedelta(days=7) else DAY)))
        s["key"] = s.Club.map(key)
        out.append(pd.DataFrame({"snap": d, "key": s.key, "elo": s.Elo})[s.key.isin(keys)])
    return pd.concat(out, ignore_index=True)



def attach_elo(m, elo):
    """Elo as of the latest snapshot strictly before match day (merge_asof backward on date-1): no leakage."""
    elo = elo.sort_values("snap")
    for side, col in (("home", "elo_h"), ("away", "elo_a")):
        q = pd.DataFrame({"key": m[side], "q": m.date - pd.Timedelta(days=1)}).reset_index().sort_values("q")
        j = pd.merge_asof(q, elo, left_on="q", right_on="snap", by="key")
        m[col] = j.set_index("index")["elo"]
    return m


def self_elo(m, init=None, min_games=0):
    """Pre-match Elo computed from the results themselves (chronological, K=20, goal-difference weighted).

    Fallback when ClubElo is unreachable. Clubs with fewer than min_games prior matches get NaN instead of a
    made-up rating. Leagues stay on separate scales (only Champions League games link them), so use ClubElo
    where you can.
    """
    elo, n, eh, ea = dict(init or {}), {}, [], []
    for r in m.itertuples():
        h, a = elo.setdefault(r.home, 1500.), elo.setdefault(r.away, 1500.)
        eh.append(h if n.get(r.home, 0) >= min_games else np.nan)
        ea.append(a if n.get(r.away, 0) >= min_games else np.nan)
        if r.hg == r.hg:
            s = 1. if r.hg > r.ag else .5 if r.hg == r.ag else 0.
            k = 20 * (1 + min(abs(r.hg - r.ag), 3) / 2) * (s - 1 / (1 + 10 ** (-(h - a + 65) / 400)))
            elo[r.home], elo[r.away] = h + k, a - k
            n[r.home], n[r.away] = n.get(r.home, 0) + 1, n.get(r.away, 0) + 1
    m["elo_h"], m["elo_a"] = eh, ea
    return m


# ---------------------------------------------------------------- live pipeline
def live(today):
    y = today.year if today.month >= 8 else today.year - 1
    parts = []
    # Six completed seasons + the current one. E0/SP1 are the leagues we predict; the rest (code "OT") only
    # give Champions League clubs a rating and recent form.
    for div in ("E0", "SP1", "D1", "I1", "F1", "P1", "N1", "T1", "B1", "G1"):
        for yy in range(y - 6, y + 1):
            try:
                parts.append(fd_uk(div, yy).assign(src="csv"))
            except RuntimeError as e:
                print(f"  skip {div} {yy}: {e}", file=sys.stderr)
    espn = espn_matches(today)
    parts.append(espn.assign(src="espn"))
    m = pd.concat(parts, ignore_index=True)
    KNOWN.update(m.home_name.map(key)); KNOWN.update(m.away_name.map(key))
    m["home"], m["away"] = m.home_name.map(canon), m.away_name.map(canon)

    # ESPN covers fixtures, the last 10 days and Champions League; the CSV wins wherever both have a match (it has shots).
    csv, esp = m[m.src == "csv"], m[m.src == "espn"]
    dup = esp.apply(lambda r: ((csv.home == r.home) & (csv.away == r.away) & ((csv.date - r.date).abs() <= pd.Timedelta(days=1))).any(), axis=1)
    m = pd.concat([csv, esp[~dup]]).sort_values("date", kind="stable").reset_index(drop=True)

    names = pd.concat([m[["date", "home", "home_name"]].set_axis(["d", "k", "n"], axis=1),
                       m[["date", "away", "away_name"]].set_axis(["d", "k", "n"], axis=1)])
    names = names.sort_values("d").groupby("k").n.last()  # newest spelling (ESPN's) for display
    m["home_name"], m["away_name"] = m.home.map(names), m.away.map(names)

    try:
        m = attach_elo(m, clubelo_table(set(m.home) | set(m.away), m.date.min(), today))
        elo_source = "clubelo"
    except Exception as e:  # ClubElo is plain HTTP only; some networks block it
        print(f"  ClubElo unavailable ({type(e).__name__}: {e}); computing ratings from results instead", file=sys.stderr)
        m, elo_source = self_elo(m, min_games=10), "self"
    soon = m[m.date > pd.Timestamp(today)]
    missing = sorted(set(soon[soon.elo_h.isna()].home_name) | set(soon[soon.elo_a.isna()].away_name))
    if missing:
        print(f"  note: no rating for {missing} (too little history or an unmapped name; see data/team_map.csv)", file=sys.stderr)

    # Players: FPL for exact Premier League gameweek stats; ESPN box scores for La Liga + Champions League
    # (and for the Premier League too if FPL is down).
    try:
        pl = [fpl_players()]
        need = ["PD", "CL"]
    except Exception as e:
        print(f"  FPL unavailable ({type(e).__name__}: {e}); using ESPN box scores for the Premier League", file=sys.stderr)
        pl, need = [], ["PL", "PD", "CL"]
    pl.append(espn_players(espn, today, need))
    return m, pd.concat(pl, ignore_index=True), elo_source


# ---------------------------------------------------------------- demo data (only with --demo)
PL = "Arsenal,Man City,Liverpool,Chelsea,Tottenham,Man United,Newcastle,Aston Villa,Brighton,West Ham,Crystal Palace,Fulham,Brentford,Bournemouth,Wolves,Everton,Nott'm Forest,Leeds,Sunderland,Burnley".split(",")
PD = "Real Madrid,Barcelona,Atletico Madrid,Athletic Club,Villarreal,Real Sociedad,Betis,Sevilla,Valencia,Girona,Celta Vigo,Osasuna,Mallorca,Getafe,Rayo Vallecano,Espanyol,Alaves,Las Palmas,Levante,Elche".split(",")
EU = "Bayern Munich,Dortmund,Leverkusen,Inter,Milan,Juventus,Napoli,Atalanta,PSG,Monaco,Benfica,Sporting CP,PSV,Galatasaray,Porto,Ajax".split(",")
CL_POOL = PL[:7] + PD[:2] + ["Atletico Madrid", "Athletic Club", "Villarreal"] + EU
TIERS = {2000: "Man City,Real Madrid,Arsenal,Liverpool,Bayern Munich,PSG,Barcelona,Inter",
         1900: "Chelsea,Tottenham,Newcastle,Atletico Madrid,Leverkusen,Dortmund,Juventus,Napoli,Milan,Atalanta,Aston Villa,Man United,Benfica,Sporting CP",
         1800: "Brighton,Villarreal,Athletic Club,Betis,Real Sociedad,Sevilla,Monaco,PSV,Porto,Galatasaray,Ajax,West Ham,Crystal Palace,Fulham,Brentford,Bournemouth"}
BASE = {t: e for e, ts in TIERS.items() for t in ts.split(",")}
FIRST = "Marco Luca Mateo Joao Kai Erik Tomas Yusuf Andre Nico Felix Omar Sven Ravi Diego Hugo".split()
LAST = "Veltri Brandt Okafor Moreau Castell Lindqvist Abara Ferrer Nowak Dalgaard Rinaldi Kessler Soto Haidar Voss Marek".split()


def round_robin(teams):
    t, n, rounds = list(teams), len(teams), []
    for r in range(n - 1):
        rounds.append([(t[i], t[n - 1 - i]) if (r + i) % 2 == 0 else (t[n - 1 - i], t[i]) for i in range(n // 2)])
        t = [t[0], t[-1]] + t[1:-1]
    return rounds + [[(b, a) for a, b in r] for r in rounds]


def squad(team):
    r = np.random.default_rng(zlib.crc32(team.encode()))
    f, l = r.permutation(FIRST)[:6], r.permutation(LAST)[:6]
    return [(f"{f[i]} {l[i]}", pos) for i, pos in enumerate(["GK", "MF", "MF", "FW", "FW", "FW"])]


def demo(today):
    """Synthetic but realistic: real club names, simulated results/players (fictional player names).

    True team strength differs from the Elo estimate (which lags), so form features carry real signal.
    """
    rng = np.random.default_rng(7)
    sat = today - timedelta(days=(today.weekday() - 5) % 7)  # latest Saturday <= today
    tue = today - timedelta(days=(today.weekday() - 1) % 7)
    rows = []
    for n in range(6):  # six seasons back; each shifted by 52 weeks
        sh = timedelta(days=364 * n)
        true = {t: BASE.get(t, 1700) + rng.normal(0, 50) for t in PL + PD + EU}
        for lg, teams in (("PL", PL), ("PD", PD)):
            for md, rnd in enumerate(round_robin(list(rng.permutation(teams)))):
                for h, a in rnd:
                    d = sat + timedelta(days=7 * (md - 36) + int(rng.integers(-1, 2))) - sh
                    rows.append((d, lg, h, a, true[h] - true[a]))
        for j in range(9):  # 9 Champions League rounds, the last two straddling "today"
            p = list(rng.permutation(CL_POOL))
            for i in range(0, len(p), 2):
                h, a = (p[i], p[i + 1]) if rng.random() < .5 else (p[i + 1], p[i])
                rows.append((tue + timedelta(days=7 * (j - 7) + int(rng.integers(0, 2))) - sh, "CL", h, a, true[h] - true[a]))
    m = pd.DataFrame(rows, columns=["date", "league", "home_name", "away_name", "dr"])
    m["date"] = pd.to_datetime(m.date)
    m = m[m.date <= pd.Timestamp(today + timedelta(days=10))].sort_values("date", kind="stable").reset_index(drop=True)
    lh, la = 1.45 * np.exp(.0011 * m.dr), 1.15 * np.exp(-.0011 * m.dr)
    played = m.date <= pd.Timestamp(today)
    m["hg"], m["ag"] = rng.poisson(lh), rng.poisson(la)
    m["hst"], m["ast"] = m.hg + rng.poisson(2.5 * lh / 1.4), m.ag + rng.poisson(2.5 * la / 1.4)
    m.loc[~played, ["hg", "ag", "hst", "ast"]] = np.nan
    m["home"], m["away"] = m.home_name.map(key), m.away_name.map(key)
    m = self_elo(m, init={key(t): float(e) for t, e in BASE.items()}).drop(columns="dr")

    sc, asp = [0, .08, .12, .25, .25, .30], [.25, .25, .15, .15, .20]
    pl = []
    for r in m[(m.date > pd.Timestamp(today - timedelta(days=8))) & played].itertuples():
        for team, name, gf, ga in ((r.home, r.home_name, r.hg, r.ag), (r.away, r.away_name, r.ag, r.hg)):
            g, a = np.zeros(6), np.zeros(6)
            for _ in range(int(gf)):
                s = rng.choice(6, p=sc)
                g[s] += 1
                x = rng.choice([1, 2, 3, 4, 5], p=asp)
                if rng.random() < .75 and x != s:
                    a[x] += 1
            shots = g + rng.poisson([0, .5, .8, 2, 2, 2.5])
            xg = np.round(shots * rng.uniform(.08, .2, 6) + g * .2, 2)
            xa = np.round(a * .35 + rng.uniform(0, .4, 6) * [0, 1, 1, .6, .6, .4], 2)
            for i, (pn, pos) in enumerate(squad(name)):
                pl.append(dict(league=r.league, date=r.date, player=pn, team=team, team_name=name, pos=pos, minutes=90,
                               goals=g[i], assists=a[i], shots=shots[i], sot=None, xg=xg[i], xa=xa[i],
                               clean_sheet=int(pos == "GK" and ga == 0), bonus=None, ict=None))
    return m, pd.DataFrame(pl, columns=PLAYER_COLS), "demo"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true", help="offline synthetic data (the only place fake data is ever used)")
    a = ap.parse_args()
    today = date.today()
    DATA.mkdir(exist_ok=True)
    m, p, elo_source = (demo if a.demo else live)(today)
    cols = ["date", "league", "home", "away", "home_name", "away_name", "hg", "ag", "hst", "ast", "elo_h", "elo_a"]
    m[cols].to_csv(DATA / "matches.csv", index=False)
    p.to_csv(DATA / "players.csv", index=False)
    (DATA / "meta.json").write_text(json.dumps({"demo": a.demo, "today": today.isoformat(), "elo_source": elo_source}))
    up = m[m.hg.isna() & (m.date > pd.Timestamp(today))]
    print(f"{len(m)} matches ({int(m.hg.notna().sum())} played, {len(up)} upcoming), {len(p)} player rows, ratings={elo_source}, demo={a.demo}")


if __name__ == "__main__":
    main()
