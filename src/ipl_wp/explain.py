"""Global and per-ball explanations from LightGBM TreeSHAP values."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ipl_wp.models import WinProbabilityModel


def global_importance(
    model: WinProbabilityModel, frame: pd.DataFrame, max_rows: int = 20000
) -> pd.DataFrame:
    """Mean absolute TreeSHAP value per feature, separately by innings."""
    rows: list[dict[str, object]] = []
    for innings, innings_model in ((1, model.innings1), (2, model.innings2)):
        subset = frame.loc[frame["innings"] == innings]
        if subset.empty:
            continue
        if len(subset) > max_rows:
            subset = subset.sample(max_rows, random_state=42)
        contrib = innings_model.shap_contributions(subset)
        # Last column is the expected-value bias.
        mean_abs = np.abs(contrib[:, :-1]).mean(axis=0)
        for feature, value in zip(innings_model.features, mean_abs, strict=True):
            rows.append(
                {
                    "innings": innings,
                    "feature": feature,
                    "mean_abs_shap": float(value),
                }
            )
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    table["rank"] = table.groupby("innings")["mean_abs_shap"].rank(
        ascending=False, method="first"
    )
    return table.sort_values(["innings", "rank"]).reset_index(drop=True)


def explain_row(model: WinProbabilityModel, row: pd.Series, top_n: int = 5) -> pd.DataFrame:
    """Top feature contributions for a single ball, in log-odds space."""
    innings = int(row["innings"])
    innings_model = model.innings1 if innings == 1 else model.innings2
    frame = pd.DataFrame([row])
    contrib = innings_model.shap_contributions(frame)[0]
    table = pd.DataFrame(
        {
            "feature": innings_model.features,
            "value": [float(row[f]) for f in innings_model.features],
            "contribution": contrib[:-1],
        }
    )
    table["abs_contribution"] = table["contribution"].abs()
    table = table.sort_values("abs_contribution", ascending=False).head(top_n)
    return table.reset_index(drop=True)


FEATURE_LABELS: dict[str, str] = {
    "legal_balls_bowled": "Legal balls bowled",
    "balls_remaining": "Balls remaining",
    "wickets_lost": "Wickets lost",
    "wickets_in_hand": "Wickets in hand",
    "runs": "Runs scored",
    "current_run_rate": "Current run rate",
    "projected_score": "Projected score",
    "venue_par": "Venue par score",
    "projected_minus_par": "Projected score minus venue par",
    "run_rate_ratio": "Run rate versus venue par rate",
    "score_vs_par": "Score versus venue par pace",
    "target_to_par": "Target divided by venue par",
    "runs_last_18": "Runs in the last 3 overs",
    "wickets_last_18": "Wickets in the last 3 overs",
    "elo_diff": "Elo difference",
    "toss_winner_is_batting": "Batting side won the toss",
    "toss_decision_bat": "Toss decision was to bat",
    "is_powerplay": "Powerplay",
    "is_death": "Death overs",
    "runs_needed": "Runs needed",
    "target": "Target",
    "required_run_rate": "Required run rate",
    "rrr_minus_crr": "Required rate minus current rate",
    "first_innings_wickets": "Wickets lost in the first innings",
    "target_minus_venue_par": "Target minus venue par",
}


def label_feature(name: str) -> str:
    return FEATURE_LABELS.get(name, name)
