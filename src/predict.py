"""Predict: upcoming-fixture probabilities + SHAP storylines + weekly highlights -> web/data/*.json.

Run: python -m src.predict    (needs data/model.joblib from src.train)
"""
import json
from datetime import date, timedelta
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

from .features import FEATURES, build

ROOT = Path(__file__).resolve().parent.parent
DATA, WEB = ROOT / "data", ROOT / "web" / "data"
OUT = "HDA"  # class 0/1/2 -> Home win / Draw / Away win


def shap_for(explainer, X, cls):
    """SHAP values of each row's predicted class (handles both shap output layouts)."""
    sv = explainer.shap_values(X)
    sv = np.stack(sv, axis=-1) if isinstance(sv, list) else np.asarray(sv)
    return sv[np.arange(len(X)), :, cls]


def story(f, r, h, a):
    """Feature -> (headline, plain-English detail). r is the feature row, h/a the team names."""
    v = r[f]
    return {
        "elo_diff": ("Class gap", f"{h if v > 0 else a} hold a {abs(v):.0f}-point Club Elo rating edge"),
        "pts5_diff": ("Recent form", f"{h} average {r['_h_pts5']:.1f} points a game over the last 5, {a} {r['_a_pts5']:.1f}"),
        "pts10_diff": ("Longer form", f"{h if v > 0 else a} have collected more points over the last 10"),
        "gd5_diff": ("Goal difference", f"{h if v > 0 else a} are winning games by more over the last 5"),
        "gd10_diff": ("Season rhythm", f"{h if v > 0 else a} have the better goal difference over the last 10"),
        "h_gf5": ("Home attack", f"{h} are scoring {v:.1f} goals a game lately"),
        "h_ga5": ("Home defence", f"{h} are conceding {v:.1f} goals a game lately"),
        "a_gf5": ("Away attack", f"{a} are scoring {v:.1f} goals a game lately"),
        "a_ga5": ("Away defence", f"{a} are conceding {v:.1f} goals a game lately"),
        "sot5_diff": ("Shot threat", f"{h if v > 0 else a} are putting more shots on target"),
        "h_home_pts5": ("Home fortress", f"{h} are taking {v:.1f} points a game at home recently"),
        "a_away_pts5": ("Road form", f"{a} are taking {v:.1f} points a game away from home recently"),
        "h_rest": ("Fatigue", f"{h} have had {v:.0f} days' rest"),
        "a_rest": ("Fatigue", f"{a} have had {v:.0f} days' rest"),
    }[f]


def predictions(m, X, bundle, today):
    cal, xgb, med = bundle["cal"], bundle["xgb"], bundle["medians"]
    sel = m.index[m.league.isin(["PL", "PD", "CL"]) & (m.date >= pd.Timestamp(today - timedelta(days=28))) & (m.date <= pd.Timestamp(today + timedelta(days=10)))]
    P = cal.predict_proba(X.loc[sel, FEATURES])
    pick = P.argmax(1)
    up = m.loc[sel, "hg"].isna().to_numpy()
    sv = np.full((len(sel), len(FEATURES)), np.nan)
    if up.any():
        sv[up] = shap_for(shap.TreeExplainer(xgb), X.loc[sel[up], FEATURES], pick[up])
    out = []
    for n, (i, r) in enumerate(m.loc[sel].iterrows()):
        item = {"id": f"{r.league}-{r.date:%Y-%m-%d}-{r.home}-{r.away}", "competition": r.league, "date": f"{r.date:%Y-%m-%d}",
                "home": r.home_name, "away": r.away_name, "probs": {k: round(float(P[n, c]), 3) for c, k in enumerate(OUT)},
                "pick": OUT[pick[n]], "status": "upcoming" if up[n] else "finished",
                "score": None if up[n] else f"{r.hg:.0f}-{r.ag:.0f}",
                "actual": None if up[n] else OUT[0 if r.hg > r.ag else 1 if r.hg == r.ag else 2],
                "low_confidence": r.league == "CL"}  # model is not trained on UCL
        if up[n]:
            row, found = X.loc[i], []
            # Rank features by SHAP, then express each as a probability change: SHAP is in log-odds, so the
            # % shown is how much the pick's probability drops when that one feature is reset to its training
            # median (approximate but readable). Only drivers that move the odds by >= 1% are worth a bullet.
            for f in sorted((f for f in FEATURES if f != "league" and pd.notna(row[f])), key=lambda f: -abs(sv[n, FEATURES.index(f)]))[:6]:
                alt = X.loc[[i], FEATURES].copy()
                alt[f] = med[f]
                delta = round(100 * (P[n, pick[n]] - cal.predict_proba(alt)[0, pick[n]]))
                if delta:
                    found.append((delta, *story(f, row, r.home_name, r.away_name)))
            item["storyline"] = [f"{t} ({d:+d}%): {x}" for d, t, x in sorted(found, key=lambda z: -abs(z[0]))[:3]] \
                or ["Evenly matched: no single factor moves the odds by more than 1%."]
        out.append(item)
    return out


# ---- weekly highlights: transparent Impact Score ------------------------------------------------
# Impact = (5*goals + 3*assists + xG + xA + 0.5*shots_on_target + 4*clean_sheet(GK/DF) + FPL bonus + ICT/10)
#          * (1 + opponent-strength bonus, max +50%)  + 2 if they scored/assisted in a win/draw decided by <= 1 goal.
# Missing fields (e.g. ESPN has no xG, FPL has no shots) count as 0.
def tags(r):
    t, gap = [], r.opp_elo - r.elo
    if r.goals >= 3: t.append("Hat-Trick Hero")
    if gap >= 100 and r.gf > r.ga and r.goals + r.assists > 0: t.append("Giant Killer")
    if (r.pos == "MF" and r.goals + r.assists >= 2) or (pd.isna(r.pos) and r.assists >= 2): t.append("Midfield Engine")
    if r.clean_sheet and r.pos in ("GK", "DF"): t.append("Clean Sheet Wall")
    if r.goals == 2: t.append("Brace Maker")
    return t or ["Impact Player"]


def takeaway(r):
    bits = [{1: "scored", 2: "scored twice", 3: "scored a hat-trick"}.get(int(r.goals), f"scored {int(r.goals)} goals")] if r.goals else []
    if r.assists: bits.append(f"set up {int(r.assists)}")
    if r.clean_sheet and not bits: bits = ["kept a clean sheet"]
    verb = "beat" if r.gf > r.ga else "drew with" if r.gf == r.ga else "lost to"
    s = f"{r.player} {' and '.join(bits)} as {r.team_name} {verb} {r.opp} {r.gf:.0f}-{r.ga:.0f}."
    if r.opp_elo - r.elo >= 100: s += f" {r.opp} are rated {r.opp_elo - r.elo:.0f} Elo points higher, so this was a big result."
    if pd.notna(r.xg) and r.xg > 0: s += f" Their shots added up to {r.xg:.1f} expected goals (xG)."
    return s


def highlights(m, today):
    pl = pd.read_csv(DATA / "players.csv", parse_dates=["date"])
    w = m[m.hg.notna()]
    ctx = pd.concat([
        pd.DataFrame({"date": w.date, "team": w.home, "opp": w.away_name, "gf": w.hg, "ga": w.ag, "elo": w.elo_h, "opp_elo": w.elo_a}),
        pd.DataFrame({"date": w.date, "team": w.away, "opp": w.home_name, "gf": w.ag, "ga": w.hg, "elo": w.elo_a, "opp_elo": w.elo_h})])
    # ESPN and FPL can disagree by a day on kickoff dates (timezones), so match within +-1 day and keep the nearest game.
    p = pl.merge(ctx, on="team", suffixes=("", "_m"))
    p["gap"] = (p.date - p.date_m).abs().dt.days
    p = p[p.gap <= 1].sort_values("gap").drop_duplicates(["player", "team", "date"])
    if p.empty:
        return {"player_of_week": {}, "standouts": []}
    for c in ("goals", "assists", "sot", "xg", "xa", "clean_sheet", "bonus", "ict"):
        p[c] = p[c].fillna(0)
    bonus = ((p.opp_elo - p.elo) / 1000).clip(0, .5).fillna(0)
    decisive = ((p.goals + p.assists > 0) & (p.gf >= p.ga) & (p.gf - p.ga <= 1)) * 2
    base = 5 * p.goals + 3 * p.assists + p.xg + p.xa + .5 * p.sot + 4 * p.clean_sheet + p.bonus + p.ict / 10
    p["impact"] = (base * (1 + bonus) + decisive).round(1)
    p = p[p.impact > 0].sort_values("impact", ascending=False)

    def card(r):
        num = lambda v: None if pd.isna(v) else round(float(v), 2)
        return {"name": r.player, "team": r.team_name, "competition": r.league, "opponent": r.opp, "result": f"{r.gf:.0f}-{r.ga:.0f}",
                "outcome": "W" if r.gf > r.ga else "D" if r.gf == r.ga else "L", "impact": float(r.impact), "tags": tags(r),
                "stats": {k: num(getattr(r, k)) for k in ("goals", "assists", "xg", "xa", "shots", "sot", "bonus", "minutes")}, "takeaway": takeaway(r)}

    best = p.groupby("league").head(1)
    rest, per, stand = p.drop(best.index), {}, []
    for r in rest.itertuples():
        if per.get(r.league, 0) < 2 and len(stand) < 6:
            per[r.league] = per.get(r.league, 0) + 1
            stand.append(card(r))
    return {"player_of_week": {r.league: card(r) for r in best.itertuples()}, "standouts": stand}


def main():
    meta = json.loads((DATA / "meta.json").read_text())
    today = date.fromisoformat(meta["today"])
    m = pd.read_csv(DATA / "matches.csv", parse_dates=["date"])
    X, _ = build(m)
    bundle = joblib.load(DATA / "model.joblib")
    stamp = {"demo": meta["demo"], "generated": today.isoformat(), "elo_source": meta.get("elo_source")}
    WEB.mkdir(parents=True, exist_ok=True)
    (WEB / "predictions.json").write_text(json.dumps({**stamp, "whatif": bundle["whatif"], "matches": predictions(m, X, bundle, today)},
                                                     ensure_ascii=False, indent=1))
    h = highlights(m, today)
    (WEB / "highlights.json").write_text(json.dumps({**stamp, "window": {"from": (today - timedelta(days=7)).isoformat(), "to": today.isoformat()}, **h},
                                                    ensure_ascii=False, indent=1))
    print(f"wrote predictions.json, highlights.json ({len(h['standouts'])} standouts), metrics.json already in {WEB}")


if __name__ == "__main__":
    main()
