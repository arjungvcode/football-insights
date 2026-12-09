"""The model must never see the future: changing results at/after a date cannot move features before it."""
import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from src.features import FEATURES, build

TEAMS = list("ABCDEFGH")


def toy(rounds=30, seed=0):
    rng, rows = np.random.default_rng(seed), []
    for r in range(rounds):
        t = rng.permutation(TEAMS)
        for i in range(0, 8, 2):
            rows.append((pd.Timestamp("2024-01-01") + pd.Timedelta(days=7 * r + int(rng.integers(0, 3))), "PL", t[i], t[i + 1],
                         *rng.poisson(1.4, 2), *rng.poisson(4, 2), 1500 + rng.normal(0, 80), 1500 + rng.normal(0, 80)))
    m = pd.DataFrame(rows, columns=["date", "league", "home", "away", "hg", "ag", "hst", "ast", "elo_h", "elo_a"])
    return m.sort_values("date", kind="stable").reset_index(drop=True)


def test_changing_the_future_does_not_change_the_past():
    m = toy()
    cut = m.date.iloc[len(m) // 2]
    m2 = m.copy()
    late = m2.date >= cut
    m2.loc[late, ["hg", "ag", "hst", "ast"]] = np.random.default_rng(1).integers(0, 9, (late.sum(), 4))
    X, X2 = build(m)[0], build(m2)[0]
    past = m.date <= cut  # rows ON the cut date change their result, but their features must not
    assert_frame_equal(X.loc[past, FEATURES], X2.loc[past, FEATURES])


def test_dropping_the_future_changes_nothing():
    m = toy()
    head = m[m.date < m.date.iloc[len(m) // 2]]
    assert_frame_equal(build(head)[0].loc[:, FEATURES], build(m)[0].loc[head.index, FEATURES])


def test_first_matches_have_no_form():
    m = toy()
    X, _ = build(m)
    first = m.index[m.date == m.date.min()]
    assert X.loc[first, ["pts5_diff", "h_gf5", "a_gf5", "h_rest"]].isna().all().all()


def test_rolling_mean_excludes_the_current_match():
    m = toy()
    X, _ = build(m)
    # first home match of A with >= 4 earlier matches: h_gf5 must equal the mean of the previous 5 goals-for
    games = pd.concat([m.assign(t=m.home, gf=m.hg), m.assign(t=m.away, gf=m.ag)]).query("t == 'A'").sort_values("date", kind="stable")
    i = next(i for i in m.index[m.home == "A"] if (games.date < m.date[i]).sum() >= 4)
    prev = games[games.date < m.date[i]].gf.tail(5)
    assert np.isclose(X.h_gf5[i], prev.mean())
