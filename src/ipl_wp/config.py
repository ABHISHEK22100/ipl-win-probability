"""Project paths and modelling constants.

Season splits are defined here so training, evaluation, and the dashboard
all agree on which years are held out.
"""

from __future__ import annotations

from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_ROOT.parents[1]

DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
RAW_JSON_DIR = RAW_DIR / "ipl_json"
ARTIFACTS_DIR = REPO_ROOT / "artifacts"

CRICSHEET_IPL_JSON_URL = "https://cricsheet.org/downloads/ipl_json.zip"

# Temporal split. Every ball of a match stays in one split.
TRAIN_SEASONS_END = 2022
VAL_SEASON = 2023
TEST_SEASONS_START = 2024

BALLS_PER_OVER = 6
REGULATION_OVERS = 20
REGULATION_BALLS = REGULATION_OVERS * BALLS_PER_OVER
MAX_WICKETS = 10

# Elo
ELO_START = 1500.0
ELO_K = 24.0

# Venue first-innings mean is shrunk toward the recent global mean.
# Only the previous three seasons enter the average, so a scoring-rate jump
# is not diluted by totals from a decade earlier.
VENUE_SHRINKAGE = 8.0
VENUE_LOOKBACK_SEASONS = 3

# Momentum window: three overs of legal deliveries.
MOMENTUM_LEGAL_BALLS = 18

# WPA leaderboards ignore tiny samples.
WPA_MIN_BALLS = 300

RANDOM_SEED = 42

# Feature sets. Chase and first innings are modelled separately because the
# first innings has no target, while the chase is dominated by runs required
# and resources remaining.
# Absolute run totals drifted sharply upward after 2022. Models therefore see
# scoring relative to the recent venue par, plus the chase resources that do
# not depend on the era: runs needed, balls left, and wickets in hand.
INNINGS1_FEATURES: list[str] = [
    "legal_balls_bowled",
    "balls_remaining",
    "wickets_in_hand",
    "run_rate_ratio",
    "score_vs_par",
    "projected_minus_par",
    "runs_last_18",
    "wickets_last_18",
    "elo_diff",
    "toss_winner_is_batting",
    "toss_decision_bat",
    "is_powerplay",
    "is_death",
]

INNINGS2_FEATURES: list[str] = [
    "runs_needed",
    "balls_remaining",
    "wickets_in_hand",
    "required_run_rate",
    "rrr_minus_crr",
    "run_rate_ratio",
    "target_minus_venue_par",
    "target_to_par",
    "runs_last_18",
    "wickets_last_18",
    "first_innings_wickets",
    "elo_diff",
    "toss_winner_is_batting",
    "is_powerplay",
    "is_death",
]

# +1 means the feature may only increase win probability, -1 the reverse.
INNINGS1_MONOTONE: dict[str, int] = {
    "wickets_in_hand": 1,
    "elo_diff": 1,
}
INNINGS2_MONOTONE: dict[str, int] = {
    "runs_needed": -1,
    "balls_remaining": 1,
    "wickets_in_hand": 1,
    "required_run_rate": -1,
    "elo_diff": 1,
}

# Seasons used only to fit the probability calibrator. Each season is scored
# by a model that never saw that season, so the calibrator is not tied to the
# single validation year.
CALIBRATION_SEASONS = (2020, 2021, 2022)
