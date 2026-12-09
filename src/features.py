"""Leakage-free feature engineering.

Rule: every rolling/cumulative value is computed per team with .shift(1) FIRST, so match t only
sees matches strictly before t. tests/test_leakage.py checks this by changing the future and
confirming the past does not move.
"""
import numpy as np
import pandas as pd

LEAGUE_CODE = {"PL": 0, "PD": 1, "CL": 2}
FEATURES = ["elo_diff", "pts5_diff", "gd5_diff", "pts10_diff", "gd10_diff", "h_gf5", "h_ga5", "a_gf5", "a_ga5",
            "sot5_diff", "h_home_pts5", "a_away_pts5", "h_rest", "a_rest", "league"]


def _long(m):
    """One row per team per match. Form is per TEAM across every competition (a UCL game tires a PL side)."""
    h = pd.DataFrame({"mid": m.index, "date": m.date, "team": m.home, "venue": 1, "gf": m.hg, "ga": m.ag, "sot": m.hst})
    a = pd.DataFrame({"mid": m.index, "date": m.date, "team": m.away, "venue": 0, "gf": m.ag, "ga": m.hg, "sot": m.ast})
    l = pd.concat([h, a]).sort_values(["date", "mid", "venue"], kind="stable").reset_index(drop=True)
    l["pts"] = np.select([l.gf > l.ga, l.gf == l.ga], [3, 1], 0).astype(float)
    l.loc[l.gf.isna(), "pts"] = np.nan  # unplayed fixtures carry no points
    l["gd"] = l.gf - l.ga
    return l


def _roll(g, col, w):
    # shift(1) BEFORE rolling: the current match is never inside its own window
    return g[col].transform(lambda x: x.shift(1).rolling(w, min_periods=w // 2 + 1).mean())


def build(m):
    """Returns (X, y). X has FEATURES plus raw '_' columns used only for storyline text; y is 0=H,1=D,2=A (NaN if unplayed)."""
    l = _long(m)
    g = l.groupby("team")
    for w in (5, 10):
        for c in ("gf", "ga", "gd", "pts", "sot"):
            l[f"{c}{w}"] = _roll(g, c, w)
    l["pts5_v"] = l.groupby(["team", "venue"])["pts"].transform(lambda x: x.shift(1).rolling(5, min_periods=3).mean())
    l["rest"] = g["date"].diff().dt.days.clip(upper=14)
    h, a = l[l.venue == 1].set_index("mid"), l[l.venue == 0].set_index("mid")
    X = pd.DataFrame(index=m.index)
    X["elo_diff"] = m.elo_h - m.elo_a
    for w in (5, 10):
        X[f"pts{w}_diff"] = h[f"pts{w}"] - a[f"pts{w}"]
        X[f"gd{w}_diff"] = h[f"gd{w}"] - a[f"gd{w}"]
    X["h_gf5"], X["h_ga5"], X["a_gf5"], X["a_ga5"] = h.gf5, h.ga5, a.gf5, a.ga5
    X["sot5_diff"] = h.sot5 - a.sot5
    X["h_home_pts5"], X["a_away_pts5"] = h.pts5_v, a.pts5_v
    X["h_rest"], X["a_rest"] = h.rest, a.rest
    X["league"] = m.league.map(LEAGUE_CODE)
    X["_h_pts5"], X["_a_pts5"] = h.pts5, a.pts5
    y = pd.Series(np.select([m.hg > m.ag, m.hg == m.ag], [0, 1], 2).astype(float), index=m.index)
    y[m.hg.isna()] = np.nan
    return X, y
