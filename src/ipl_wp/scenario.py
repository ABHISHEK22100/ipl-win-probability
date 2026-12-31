"""Build a model-ready chase scenario for the what-if simulator."""

from __future__ import annotations

import pandas as pd

from ipl_wp.config import REGULATION_BALLS


def chase_scenario(
    *,
    runs_needed: int,
    balls_remaining: int,
    wickets_in_hand: int,
    target: int,
    venue_par: float,
    elo_diff: float,
    toss_winner_is_batting: int = 0,
    runs_last_18: int | None = None,
    wickets_last_18: int = 0,
    first_innings_wickets: int = 6,
) -> pd.DataFrame:
    """Return a one-row frame with the chase features the model expects.

    Momentum defaults to a neutral three-over window: the recent rate matches
    the rate required so far in the chase, unless the caller overrides it.
    """
    balls_remaining = int(max(min(balls_remaining, REGULATION_BALLS), 0))
    wickets_in_hand = int(max(min(wickets_in_hand, 10), 0))
    runs_needed = int(max(runs_needed, 0))
    legal_balls = REGULATION_BALLS - balls_remaining
    runs = max(int(target) - runs_needed, 0)
    current_rr = (runs * 6.0 / legal_balls) if legal_balls else 0.0
    if balls_remaining > 0:
        required_rr = min(runs_needed * 6.0 / balls_remaining, 36.0)
    elif runs_needed > 0:
        required_rr = 36.0
    else:
        required_rr = 0.0
    if runs_last_18 is None:
        # Neutral prior: three overs scored at the chase's required rate so far,
        # capped to a plausible T20 burst.
        implied = required_rr if legal_balls == 0 else current_rr
        runs_last_18 = int(round(min(max(implied, 0.0), 18.0) * 3))
    venue_rr = venue_par / 20.0 if venue_par else 8.0
    run_rate_ratio = (current_rr / venue_rr) if legal_balls and venue_rr else 1.0
    row = {
        "innings": 2,
        "runs_needed": runs_needed,
        "balls_remaining": balls_remaining,
        "wickets_in_hand": wickets_in_hand,
        "required_run_rate": required_rr,
        "rrr_minus_crr": required_rr - current_rr,
        "run_rate_ratio": run_rate_ratio,
        "target_minus_venue_par": target - venue_par,
        "target_to_par": (target / venue_par) if venue_par else 0.0,
        "runs_last_18": runs_last_18,
        "wickets_last_18": wickets_last_18,
        "first_innings_wickets": first_innings_wickets,
        "elo_diff": elo_diff,
        "toss_winner_is_batting": int(toss_winner_is_batting),
        "is_powerplay": int(legal_balls <= 36),
        "is_death": int(legal_balls >= 91),
        "venue_par": venue_par,
        "target": target,
        "runs": runs,
        "current_run_rate": current_rr,
        "legal_balls_bowled": legal_balls,
    }
    return pd.DataFrame([row])
