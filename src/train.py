"""Train: chronological split -> XGBoost -> probability calibration -> benchmark against an Elo baseline.

Run: python -m src.train      (needs data/matches.csv from src.ingest)
"""
import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from xgboost import XGBClassifier

from .features import FEATURES, build

ROOT = Path(__file__).resolve().parent.parent
DATA, WEB = ROOT / "data", ROOT / "web" / "data"
WHATIF = ["elo_diff", "pts5_diff"]  # the two features the browser "what-if" sliders can move


def scores(p, y):
    # Log-loss punishes confident wrong answers; Brier is the squared error of the probabilities.
    return {"log_loss": round(float(log_loss(y, p, labels=[0, 1, 2])), 4),
            "brier": round(float(((p - np.eye(3)[y]) ** 2).sum(1).mean()), 4),
            "accuracy": round(float((p.argmax(1) == y).mean()), 4), "n": int(len(y))}


def main():
    m = pd.read_csv(DATA / "matches.csv", parse_dates=["date"])
    meta = json.loads((DATA / "meta.json").read_text())
    demo = meta["demo"]
    X, y = build(m)

    # Train only on league matches with a result. UCL has no historical CSV, so it is predicted
    # out-of-distribution (via Elo + form) and flagged low-confidence in the UI.
    d = m[m.league.isin(["PL", "PD"]) & y.notna()].sort_values("date")
    i, j = int(len(d) * .70), int(len(d) * .85)
    # Strictly chronological: never a random split, or the model would train on the future.
    tr, va, te = d.index[:i], d.index[i:j], d.index[j:]
    def part(ix):
        return X.loc[ix, FEATURES], y.loc[ix].astype(int)
    (Xtr, ytr), (Xva, yva), (Xte, yte) = part(tr), part(va), part(te)

    xgb = XGBClassifier(n_estimators=600, learning_rate=.03, max_depth=3, subsample=.8, colsample_bytree=.8,
                        min_child_weight=5, objective="multi:softprob", eval_metric="mlogloss",
                        early_stopping_rounds=40, random_state=0, n_jobs=-1)
    xgb.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)  # validation stops training before it overfits
    # Raw boosted probabilities are usually over-confident. Calibrate on the validation slice (frozen model),
    # leaving the test slice completely untouched for an honest score.
    cal = CalibratedClassifierCV(FrozenEstimator(xgb), method="sigmoid").fit(Xva, yva)

    # Baseline: logistic regression on Elo difference alone; its intercept is the home advantage.
    base = LogisticRegression().fit(Xtr[["elo_diff"]].fillna(0), ytr)
    pm, pb = cal.predict_proba(Xte), base.predict_proba(Xte[["elo_diff"]].fillna(0))
    lg = m.loc[te, "league"].to_numpy()
    out = {"demo": demo, "elo_source": meta.get("elo_source"), "generated": pd.Timestamp.now().strftime("%Y-%m-%d"),
           "split": {k: [ix.map(m.date).min().strftime("%Y-%m-%d"), ix.map(m.date).max().strftime("%Y-%m-%d"), len(ix)]
                     for k, ix in (("train", tr), ("validation", va), ("test", te))},
           "overall": {"model": scores(pm, yte.to_numpy()), "baseline": scores(pb, yte.to_numpy())},
           "by_league": {L: {"model": scores(pm[lg == L], yte.to_numpy()[lg == L]),
                             "baseline": scores(pb[lg == L], yte.to_numpy()[lg == L])} for L in ("PL", "PD") if (lg == L).any()}}
    WEB.mkdir(parents=True, exist_ok=True)
    (WEB / "metrics.json").write_text(json.dumps(out, indent=1))

    # Small linear surrogate for the in-browser what-if sliders (the real XGBoost can't run in a browser).
    # Each slider gets its own one-feature fit: together Elo and form are collinear, which flips the form sign
    # and would make "better form" LOWER the win chance. Standalone fits answer the slider's actual question:
    # "if this gap were bigger, how do the odds move?".
    sur = [LogisticRegression(C=10).fit(Xtr[[f]].fillna(0), ytr).coef_[:, 0] for f in WHATIF]
    coef = np.array(sur).T  # rows: H, D, A; columns: WHATIF features
    joblib.dump({"xgb": xgb, "cal": cal, "medians": Xtr.median(),
                 "whatif": {"features": WHATIF, "coef": coef.round(5).tolist()}}, DATA / "model.joblib")

    o, b = out["overall"]["model"], out["overall"]["baseline"]
    table = ("| | Log-loss | Brier | Accuracy |\n|---|---|---|---|\n"
             f"| Model | {o['log_loss']} | {o['brier']} | {o['accuracy']:.1%} |\n"
             f"| Elo baseline | {b['log_loss']} | {b['brier']} | {b['accuracy']:.1%} |\n"
             f"\n<sub>{'DEMO (synthetic data): not a real result. ' if demo else ''}Test set: {o['n']} matches, {out['split']['test'][0]} to {out['split']['test'][1]}. Lower log-loss and Brier are better.</sub>")
    readme = ROOT / "README.md"
    if readme.exists():
        readme.write_text(re.sub(r"(<!-- BENCHMARK -->).*?(<!-- /BENCHMARK -->)", lambda _: f"<!-- BENCHMARK -->\n{table}\n<!-- /BENCHMARK -->", readme.read_text(), flags=re.S))
    print(json.dumps(out["overall"], indent=1))


if __name__ == "__main__":
    main()
