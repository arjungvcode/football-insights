# Football Insights

Premier League, La Liga and Champions League match predictions with plain-English reasons, a weekly
player spotlight, and a "Dad vs. The AI" prediction game. Static site, free to host.

## How it works

```text
football-insights/
├── data/                     team_map.csv (club-name aliases), cached Elo + scorer snapshots
├── src/
│   ├── ingest.py             live sources or --demo -> data/matches.csv, players.csv
│   ├── features.py           leakage-free rolling form, rest, Elo difference
│   ├── train.py              chronological split, XGBoost + calibration, Elo baseline, benchmark
│   └── predict.py            predictions.json, highlights.json (SHAP storylines, Impact Score)
├── tests/test_leakage.py     proves no future data reaches a feature
├── web/                      static dashboard (reads web/data/*.json)
└── .github/workflows/weekly_update.yml
```

- **Data:** football-data.org (fixtures, results, scorers), ClubElo (club strength, which also lets
  Champions League opponents from other leagues be compared), football-data.co.uk (six seasons of PL and
  La Liga results with shots on target). Optional `soccerdata` adds xG/xA.
- **No leakage:** every rolling value is computed per team after `.shift(1)`; Elo is taken from the last
  snapshot *before* match day. `pytest` changes the future and checks the past does not move.
- **Model:** XGBoost (Home/Draw/Away), calibrated on a held-out validation slice, scored on a final test
  slice it never saw. Compared against a baseline that only knows Elo and home advantage.
- **Champions League** is predicted with the league-trained model (there is no historical UCL CSV), so it
  is flagged "Lower confidence".
- **SHAP storylines:** SHAP ranks the drivers; each is shown as the change in probability when that one
  feature is reset to its typical value (approximate).
- **What-if sliders** use a small linear stand-in for the model (XGBoost cannot run in a browser), applied
  on top of the real probabilities.

## Benchmark

<!-- BENCHMARK -->
| | Log-loss | Brier | Accuracy |
|---|---|---|---|
| Model | 1.0413 | 0.6253 | 48.1% |
| Elo baseline | 1.0286 | 0.6164 | 47.2% |

<sub>Test set: 728 matches, 2025-12-20 to 2026-12-07. Lower log-loss and Brier are better.</sub>
<!-- /BENCHMARK -->

## Try it now (no API key)

```bash
pip install -r requirements.txt
python -m src.ingest --demo && python -m src.train && python -m src.predict
python -m http.server -d web 8000     # open http://localhost:8000
```

Demo mode uses real club names with simulated results and fictional players. The site shows a banner.

## Run it live (no API key, no `.env`)

```bash
python -m src.ingest && python -m src.train && python -m src.predict
python -m http.server -d web 8000
```

Everything comes from free public endpoints: ESPN scoreboard and match summaries (fixtures, scorers, assists,
shots, minutes), the Fantasy Premier League API (weekly PL points, bonus, ICT), football-data.co.uk CSVs (history)
and ClubElo (ratings). Responses are cached in `data/cache/`. If ClubElo is unreachable, ratings are computed
from results instead (the site says so). If a club has no rating, add a row to `data/team_map.csv`
(`alias,canonical`, canonical is the ClubElo spelling).

Impact Score = (5 goals + 3 assists + xG + xA + 0.5 shots on target + 4 clean sheet (GK/DF) + FPL bonus + ICT/10)
x (1 + up to 50% for a stronger opponent) + 2 for a decisive contribution. Missing fields count as 0.

## Weekly automation

Enable GitHub Pages with source "GitHub Actions". `weekly_update.yml` runs every Monday with no secrets,
refreshes everything, commits the JSON, and redeploys `web/`.

## Keeping it running

Free to host: public-repo Actions and Pages cost nothing, and the weekly run uses no keys and no AI calls.

- **Schedule stopped?** GitHub pauses scheduled workflows after about 60 days without repo activity and emails you.
  Open the **Actions** tab, pick **Weekly update**, and click **Enable workflow**, then **Run workflow**.
- **A run failed?** The site keeps the last good data. Open the failed run and read the red step. Usually an
  ESPN or FPL endpoint changed or timed out; re-run it first.
- **Club name warning ("no rating for ...")?** Add a row to `data/team_map.csv`: the name as ESPN spells it,
  then the football-data.co.uk or ClubElo spelling (`Hull City,Hull`). Commit, then re-run the workflow.
- **New season?** Check the first few runs: the match list can be thin in summer, and promoted clubs may need a
  `team_map.csv` row.

## Known limits

- Only 9 of 36 Champions League clubs have domestic history here, so UCL predictions are rough and flagged low confidence.
- ESPN has no xG/xA, so only PL players (FPL) carry ICT and bonus; La Liga and UCL scores use goals, assists, shots on target and clean sheets.
- Club-name aliases in `data/team_map.csv` are best effort. New clubs will need a row.
- Predictions are probabilities from a small model; football is noisy. This is for fun, not betting.
