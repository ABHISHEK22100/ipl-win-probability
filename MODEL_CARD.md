# Model card: IPL ball-by-ball win probability

**Author:** Abhishek Kumar  
**Model:** Two LightGBM classifiers, one for each innings  
**Task:** Estimate the batting side's probability of winning, after each delivery  
**Data:** Cricsheet IPL ball-by-ball JSON, seasons 2008–2026

## Intended use

This model is a portfolio and interview demonstration of a leakage-safe sports forecasting pipeline. It is not a betting product, and it is not an official IPL statistic.

## What the model predicts

After every regulation delivery, the model outputs `P(batting side wins)`.

- Innings 1 has no target. The first-innings model uses scoring relative to a recent venue par, wickets in hand, recent momentum, Elo, and the toss.
- Innings 2 is a chase. The chase model is driven mainly by required run rate, runs needed, balls remaining, and wickets in hand.

The two innings are separate models because the state spaces differ. A first-innings row does not carry dummy chase features.

## Training data and exclusions

The Cricsheet archive used here contains 1,243 matches from 18 April 2008 to 31 May 2026.

A match is excluded from training and evaluation when:

- the result is a tie, including ties decided by a super over
- the result is a no-result
- the chase target allots fewer than 20 overs, whether or not Cricsheet tags the match as D/L

Those matches remain in the parsed tables. Super-over deliveries are parsed and flagged, then left out of the model.

Eligible matches: 1,185.

## Split

- Train: 2008–2022, 906 eligible matches
- Validation: 2023, 71 eligible matches
- Test: 2024–2026, 208 eligible matches, 50,069 deliveries

Every ball of a match stays in one split. The split is by season, never random.

## Features and leakage controls

- Elo is snapshotted before the match and updated only afterwards.
- Venue par uses first-innings totals from earlier matches in the previous three seasons, shrunk toward the recent global mean.
- Momentum uses only deliveries already bowled in the current innings.
- The match winner is the label and is not a feature.

## Calibration

Platt scaling and isotonic regression were checked with a forward protocol on seasons through 2023: fit on the previous season, score the next. Mean forward log loss was 0.5635 for the raw model, 0.5695 for Platt, and 0.5968 for isotonic. The deployed probabilities are therefore the raw LightGBM scores. Reliability on the test seasons is reported in the dashboard.

## Test metrics

| Model | Log loss | Brier |
| --- | ---: | ---: |
| Required-rate heuristic | 0.5368 | 0.1823 |
| Logistic regression | 0.5221 | 0.1755 |
| LightGBM | 0.5213 | 0.1760 |

LightGBM has the lowest test log loss. Logistic regression has a slightly lower Brier score. On the first innings, logistic regression is slightly ahead on log loss (0.6197 vs 0.6263). On the chase, LightGBM is ahead (0.4075 vs 0.4162).

## Limitations

- First-innings win probability is noisy. A T20 total does not determine the result.
- Scoring rates rose sharply after 2022. Relative features reduce that drift; they do not remove it.
- The model does not know the playing XI, pitch report, or dew.
- Win Probability Added inherits the model's errors and rewards situation, not only skill.
- Reduced-overs matches are excluded rather than modelled with a DLS resource table.

## Licence and attribution

Match data: [Cricsheet](https://cricsheet.org/), licensed under the [Open Data Commons Attribution License](https://opendatacommons.org/licenses/by/1-0/).
