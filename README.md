# IPL ball-by-ball win probability

A leakage-safe LightGBM model that estimates each IPL side's chance of winning after every delivery, with a Streamlit dashboard for match worms, what-if chases, and player impact.

**Author:** Abhishek Kumar · Final-year B.Tech, University of Lucknow

![Match Explorer, 2019 IPL final](docs/screenshots/match_explorer.png)

## Why this project

A T20 score is hard to read on its own. 54 needed off 36 balls is comfortable with eight wickets in hand and desperate with three. This project turns that live state into a probability, then uses the probability to find turning points and to credit players with Win Probability Added.

The dashboard opens from cached artefacts. No API key is required.

## Key results

Numbers below come from this repository's evaluation artefacts (`artifacts/metrics_comparison.csv`, `artifacts/data_summary.json`, `artifacts/run_snapshot.json`). Lower log loss is better.

Ball-by-ball files are from [Cricsheet](https://cricsheet.org/). This build covers **1,243 IPL matches** from **18 April 2008 to 31 May 2026** (seasons **2008–2026**). After dropping reduced, tied, and no-result games, **1,185** matches are eligible for modelling.

The split is by season. Every ball of a match stays together.

| Split | Seasons | Eligible matches |
| --- | --- | ---: |
| Train | 2008–2022 | 906 |
| Validation | 2023 | 71 |
| Test | 2024–2026 | 208 matches, 50,069 deliveries |

Held-out test seasons:

| Model | Log loss | Brier | Log loss, innings 1 | Log loss, innings 2 |
| --- | ---: | ---: | ---: | ---: |
| Required-rate heuristic | 0.5368 | 0.1823 | 0.6293 | 0.4366 |
| Logistic regression | 0.5221 | 0.1755 | 0.6197 | 0.4162 |
| LightGBM | **0.5213** | 0.1760 | 0.6263 | **0.4075** |

LightGBM has the lowest test log loss (0.5213 vs 0.5221 for logistic regression vs 0.5368 for the heuristic). The chase is where the tree model pulls away: innings-2 log loss is 0.4075 vs 0.4162 for logistic regression. Logistic regression is slightly ahead on Brier score and on the first innings.

LightGBM log loss by phase on the test seasons: powerplay 0.5925, middle overs 0.5146, death overs 0.4365.

A forward calibration check that stops at 2023 found mean log loss **0.5635** for the raw model, **0.5695** for Platt scaling, and **0.5968** for isotonic regression. Post-hoc maps did not help the following season, so the deployed probabilities are the raw LightGBM scores.

## Method

Features on a delivery use the state **after** that delivery, plus context from earlier matches only.

- Innings, runs, legal balls remaining, wickets in hand
- Current run rate and, in the chase, required run rate
- Runs and wickets in the last three overs
- First-innings score context for the chase
- Venue par from earlier matches at that ground
- Toss
- Elo difference, updated only after each completed match

Absolute totals drifted upward after 2022. The models therefore see scoring relative to a recent venue par: projected score minus par, score versus par pace, and target divided by par.

The first innings and the chase are separate LightGBM models. The first innings has no target. The chase is a resources problem. One shared model would have to carry dummy chase columns through the first innings.

Baselines:

1. A fixed heuristic. In the chase it compares the required rate with a wicket-adjusted par rate. In the first innings it compares the score with venue par pace. Coefficients were chosen on the training seasons only.
2. Logistic regression on the same features as LightGBM.

Leakage controls:

- Elo is snapshotted before the match and updated only afterwards.
- Venue par uses first-innings totals from earlier matches in the previous three seasons, shrunk toward the recent global mean.
- The match winner is the label and is never a feature.

```mermaid
flowchart LR
  A[Cricsheet IPL JSON] --> B[Parse deliveries]
  B --> C[Match and ball tables]
  C --> D[Pre-match Elo and venue par]
  D --> E[Ball features]
  E --> F[Season split]
  F --> G[Heuristic and logistic baselines]
  F --> H[LightGBM per innings]
  H --> I[Test metrics and reliability]
  H --> J[Turning points and WPA]
  H --> K[TreeSHAP]
  I --> L[Streamlit dashboard]
  J --> L
  K --> L
```

## Data

Match files come from [Cricsheet](https://cricsheet.org/downloads/ipl_json.zip), licensed under the [Open Data Commons Attribution License](https://opendatacommons.org/licenses/by/1-0/). This project is not affiliated with the IPL or with Cricsheet.

| Season | Matches |
| --- | ---: |
| 2008 | 58 |
| 2009 | 57 |
| 2010 | 60 |
| 2011 | 73 |
| 2012 | 74 |
| 2013 | 76 |
| 2014 | 60 |
| 2015 | 59 |
| 2016 | 60 |
| 2017 | 59 |
| 2018 | 60 |
| 2019 | 60 |
| 2020 | 60 |
| 2021 | 60 |
| 2022 | 74 |
| 2023 | 74 |
| 2024 | 71 |
| 2025 | 74 |
| 2026 | 74 |

Parsing choices:

- A wide or a no-ball does not consume a legal ball. Byes and leg-byes do.
- Retired hurt is not counted as a wicket. Every other dismissal kind is.
- Super overs are parsed and flagged, then excluded from the model. A tie decided by a super over is excluded from training because the regulation match did not produce a winner.
- No-results are excluded from training.
- A match is treated as reduced when the outcome method is D/L **or** the chase target allots fewer than 20 overs. Several rain-affected games have a revised target without a D/L tag. Reduced matches are excluded from training and evaluation rather than scored with a homemade DLS table.
- Eligible matches: **1,185**. Reduced: 34. Ties: 16. No-results: 9. One reduced match is also a no-result, so the exclusion reasons are not a simple sum.

Renamed franchises are mapped to the current name: Delhi Daredevils → Delhi Capitals, Kings XI Punjab → Punjab Kings, Royal Challengers Bangalore → Royal Challengers Bengaluru, Rising Pune Supergiants → Rising Pune Supergiant. Deccan Chargers, Pune Warriors, Kochi Tuskers Kerala, and Gujarat Lions keep their own names.

Venue strings that changed after a rename are mapped to one label, including Feroz Shah Kotla → Arun Jaitley Stadium, Sardar Patel Stadium → Narendra Modi Stadium, and Chinnaswamy's Bangalore/Bengaluru spellings.

Raw Cricsheet downloads are not stored in git. Rebuild them with the commands below.

## Dashboard

The cached artefacts in `artifacts/` are enough to open the app.

- **Match Explorer** — season and match picker, win-probability worm, wickets, boundaries, turning points, and a ball replay
- **What-If Simulator** — a chase scenario with a short explanation
- **Player Impact** — WPA leaderboards
- **Model Quality** — metrics, reliability, the calibration check, and feature importance

![2019 final worm chart](docs/screenshots/worm_2019_final.png)

![What-If Simulator](docs/screenshots/what_if_simulator.png)

![Player Impact](docs/screenshots/player_impact.png)

![Model Quality](docs/screenshots/model_quality.png)

For every scored match, the pipeline ranks deliveries by the absolute change in the batting side's win probability. One line from the 2019 final, which Mumbai Indians won by one run:

> Over 19.4: wicket of SR Watson, Chennai Super Kings win probability falls from 54% to 28%

Win Probability Added is the change in the batting side's win probability on a delivery. The batter receives that change. The bowler receives the opposite change. With a minimum of 300 balls, the all-time batting leaders in this build are DA Warner, AB de Villiers, and CH Gayle. The bowling leaders are SP Narine, Rashid Khan, and R Ashwin.

On the test seasons, TreeSHAP ranks required run rate, the gap between required and current rate, runs needed, and wickets in hand as the chase model's largest movers. The first-innings model is moved most by projected score versus venue par.

## Tech stack

- Python 3.11+
- pandas, NumPy, PyArrow
- LightGBM, scikit-learn
- Streamlit, Plotly
- pytest, Ruff
- GitHub Actions

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
streamlit run app/Match_Explorer.py
```

Or with the Makefile:

```bash
make setup
make app
```

Run tests and lint:

```bash
pytest -q
ruff check src tests app
```

To rebuild from the raw Cricsheet download (writes `data/raw/`, which is gitignored):

```bash
python -m ipl_wp download
python -m ipl_wp parse
python -m ipl_wp train
python -m ipl_wp evaluate
streamlit run app/Match_Explorer.py
```

The same rebuild path is `make data && make train && make evaluate && make app` after `make setup`.

## Project layout

```text
src/ipl_wp/          parser, features, models, evaluation
app/                 Streamlit dashboard
tests/               parsing, leakage, scenario, and wording checks
artifacts/           cached tables, metrics, and the trained model
docs/screenshots/    dashboard screenshots
.github/workflows/   CI: install, lint, and test on push
MODEL_CARD.md        intended use, split, metrics, and limitations
```

## Tests

The tests cover wides and no-balls, retired hurt, reduced targets without a D/L tag, super overs, franchise aliases, venue par leakage, pre-match Elo, the season split, the what-if chase features, and singular/plural result wording.

## Limitations

- The first innings is hard to price. Log loss stays near 0.62.
- The model does not see the playing XI, the pitch, or dew.
- Reduced matches are excluded, not modelled.
- WPA depends on the situation and on this probability model. It is not a pure skill measure.
- This is a portfolio demonstration, not a betting product and not an official IPL statistic.

## Next steps

- A resource table for reduced chases, so those matches can be scored rather than dropped
- Player-level priors that stay leakage-safe
- A separate, clearly labelled model for super overs

## Author

Abhishek Kumar  
Final-year B.Tech, University of Lucknow

## Licence and data credit

Code: [MIT](LICENSE), copyright 2026 Abhishek Kumar.

Match data: [Cricsheet](https://cricsheet.org/), [Open Data Commons Attribution License](https://opendatacommons.org/licenses/by/1-0/).
