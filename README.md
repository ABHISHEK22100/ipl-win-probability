# IPL ball-by-ball win probability

A live win-probability model for Indian Premier League matches, with a small Streamlit dashboard. After every delivery, the model estimates each side's chance of winning using only information that was available at that moment.

**Author:** Abhishek Kumar

## Problem

A T20 score is hard to read on its own. 54 needed off 36 balls is comfortable with eight wickets in hand and desperate with three. This project turns that state into a probability, then uses the probability to find turning points and to credit players with Win Probability Added.

## Data

Ball-by-ball files come from [Cricsheet](https://cricsheet.org/downloads/ipl_json.zip), licensed under the [Open Data Commons Attribution License](https://opendatacommons.org/licenses/by/1-0/).

The archive used for this build covers **1,243 matches** from **18 April 2008 to 31 May 2026**, seasons **2008 through 2026**.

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

### Parsing choices

- A wide or a no-ball does not consume a legal ball. Byes and leg-byes do.
- Retired hurt is not counted as a wicket. Every other dismissal kind is.
- Super overs are parsed and flagged, then excluded from the model. A tie decided by a super over is excluded from training because the regulation match did not produce a winner.
- No-results are excluded from training.
- A match is treated as reduced when the outcome method is D/L **or** the chase target allots fewer than 20 overs. Several rain-affected games have a revised target without a D/L tag. Reduced matches are excluded from training and evaluation rather than scored with a homemade DLS table.
- Eligible matches: **1,185**. Reduced: 34. Ties: 16. No-results: 9. One reduced match is also a no-result, so the exclusion reasons are not a simple sum.

### Franchise and venue names

Renamed franchises are mapped to the current name:

| Cricsheet name | Name used here |
| --- | --- |
| Delhi Daredevils | Delhi Capitals |
| Kings XI Punjab | Punjab Kings |
| Royal Challengers Bangalore | Royal Challengers Bengaluru |
| Rising Pune Supergiants | Rising Pune Supergiant |

Deccan Chargers, Pune Warriors, Kochi Tuskers Kerala, and Gujarat Lions keep their own names. They were not treated as later franchises.

Venue strings that changed after a rename are mapped to one label, including Feroz Shah Kotla → Arun Jaitley Stadium, Sardar Patel Stadium → Narendra Modi Stadium, and Chinnaswamy's Bangalore/Bengaluru spellings.

## Architecture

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

## Features

Features on a delivery use the state **after** that delivery, plus context from earlier matches only.

- Innings, runs, legal balls remaining, wickets in hand
- Current run rate and, in the chase, required run rate
- Runs and wickets in the last three overs
- First-innings score context for the chase
- Venue par from earlier matches at that ground
- Toss
- Elo difference, updated only after each completed match

Absolute totals drifted upward after 2022. The models therefore see scoring relative to a recent venue par: projected score minus par, score versus par pace, and target divided by par.

## Models

The first innings and the chase are separate LightGBM models. The first innings has no target. The chase is a resources problem. One shared model would have to carry dummy chase columns through the first innings.

Baselines:

1. A fixed heuristic. In the chase it compares the required rate with a wicket-adjusted par rate. In the first innings it compares the score with venue par pace. Coefficients were chosen on the training seasons only.
2. Logistic regression on the same features as LightGBM.

Split:

- Train: 2008–2022, 906 eligible matches
- Validation: 2023, 71 eligible matches
- Test: 2024–2026, 208 eligible matches, 50,069 deliveries

The split is by season. Every ball of a match stays together.

### Calibration

Platt scaling and isotonic regression were tested with a forward check that stops at 2023: fit on the previous season, score the next. Mean forward log loss was **0.5635** raw, **0.5695** Platt, and **0.5968** isotonic. Post-hoc maps did not help the following season, so the deployed probabilities are the raw LightGBM scores. The reliability diagram on the test seasons is in the dashboard.

### Test results

| Model | Log loss | Brier | Log loss, innings 1 | Log loss, innings 2 |
| --- | ---: | ---: | ---: | ---: |
| Required-rate heuristic | 0.5368 | 0.1823 | 0.6293 | 0.4366 |
| Logistic regression | 0.5221 | 0.1755 | 0.6197 | 0.4162 |
| LightGBM | 0.5213 | 0.1760 | 0.6263 | 0.4075 |

LightGBM has the lowest test log loss. Logistic regression has a slightly lower Brier score, and it is slightly ahead on the first innings. The chase is where the tree model pulls away.

LightGBM log loss by phase on the test seasons: powerplay 0.5925, middle overs 0.5146, death overs 0.4365.

## Turning points

For every scored match, the pipeline ranks deliveries by the absolute change in the batting side's win probability and writes a sentence such as:

> Over 19.4: wicket of SR Watson, Chennai Super Kings win probability falls from 54% to 28%

That line is from the 2019 final, which Mumbai Indians won by one run.

## Player impact

Win Probability Added is the change in the batting side's win probability on a delivery. The batter receives that change. The bowler receives the opposite change.

With a minimum of 300 balls, the all-time batting leaders in this build are DA Warner, AB de Villiers, and CH Gayle. The bowling leaders are SP Narine, Rashid Khan, and R Ashwin.

WPA is situation-weighted. A six in a tight chase moves the probability more than a six in a finished match. It is not a pure skill measure, and it inherits the model's errors.

## Explainability

LightGBM's TreeSHAP values give global importance and a per-ball explanation. On the test seasons, the chase model is moved most by required run rate, the gap between required and current rate, runs needed, and wickets in hand. The first-innings model is moved most by projected score versus venue par.

## Dashboard

```bash
make setup
make app
```

The cached artefacts in `artifacts/` are enough to open the app. To rebuild from the raw download:

```bash
make data
make train
make evaluate
make app
```

Pages:

- **Match Explorer** — season and match picker, win-probability worm, wickets, boundaries, turning points, and a ball replay
- **What-If Simulator** — a chase scenario with a short explanation
- **Player Impact** — WPA leaderboards
- **Model Quality** — metrics, reliability, the calibration check, and feature importance

![Match Explorer, 2019 final](docs/screenshots/match_explorer.png)

![2019 final worm chart](docs/screenshots/worm_2019_final.png)

![What-If Simulator](docs/screenshots/what_if_simulator.png)

![Player Impact](docs/screenshots/player_impact.png)

![Model Quality](docs/screenshots/model_quality.png)

## Project layout

```text
src/ipl_wp/     parser, features, models, evaluation
app/            Streamlit dashboard
tests/          parsing, leakage, and scenario checks
artifacts/      cached tables and the trained model
```

## Tests

```bash
make test
make lint
```

The tests cover wides and no-balls, retired hurt, reduced targets without a D/L tag, super overs, franchise aliases, venue par leakage, pre-match Elo, and the season split.

## Limitations

- The first innings is hard to price. Log loss stays near 0.62.
- The model does not see the playing XI, the pitch, or dew.
- Reduced matches are excluded, not modelled.
- WPA depends on the situation and on this probability model.

## Next steps

- A resource table for reduced chases, so those matches can be scored rather than dropped
- Player-level priors that stay leakage-safe
- A separate, clearly labelled model for super overs

## Author

Abhishek Kumar
