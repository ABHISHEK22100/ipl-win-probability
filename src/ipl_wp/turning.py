"""Turning points: the deliveries that moved win probability the most."""

from __future__ import annotations

import pandas as pd

from ipl_wp.format import count_noun


def _pct(value: float) -> str:
    return f"{value * 100:.0f}%"


def describe_ball(row: pd.Series, wp_before: float, wp_after: float) -> str:
    """Plain-English description of one delivery's win-probability swing.

    Probabilities are from the batting side's perspective, matching the model.
    """
    label = row["ball_label"]
    batting = row["batting_team"]
    swing_from = _pct(wp_before)
    swing_to = _pct(wp_after)
    direction = "rises" if wp_after >= wp_before else "falls"

    if bool(row["is_wicket"]) and row["player_out"]:
        event = f"wicket of {row['player_out']}"
    elif bool(row["is_six"]):
        event = f"six by {row['batter']}"
    elif bool(row["is_four"]):
        event = f"four by {row['batter']}"
    elif int(row["runs_total"]) == 0:
        event = f"dot ball to {row['batter']}"
    else:
        runs = int(row["runs_total"])
        event = f"{count_noun(runs, 'run')} from {row['batter']}"

    return (
        f"Over {label}: {event}, {batting} win probability {direction} "
        f"from {swing_from} to {swing_to}"
    )


def match_turning_points(match_balls: pd.DataFrame, top_n: int = 5) -> pd.DataFrame:
    """Largest absolute swings in batting-side win probability for one match.

    ``match_balls`` must be ordered and include the innings start row so the
    first delivery has a well-defined previous probability.
    """
    frame = match_balls.sort_values(["innings", "delivery_index"]).reset_index(drop=True)
    records: list[dict[str, object]] = []
    for innings, group in frame.groupby("innings", sort=True):
        group = group.reset_index(drop=True)
        for i in range(1, len(group)):
            prev = group.iloc[i - 1]
            cur = group.iloc[i]
            if int(cur["delivery_index"]) == 0:
                continue
            wp_before = float(prev["win_prob_batting"])
            wp_after = float(cur["win_prob_batting"])
            swing = wp_after - wp_before
            records.append(
                {
                    "match_id": cur["match_id"],
                    "innings": int(innings),
                    "delivery_index": int(cur["delivery_index"]),
                    "ball_label": cur["ball_label"],
                    "batter": cur["batter"],
                    "bowler": cur["bowler"],
                    "player_out": cur["player_out"],
                    "runs_total": int(cur["runs_total"]),
                    "is_wicket": bool(cur["is_wicket"]),
                    "wp_before": wp_before,
                    "wp_after": wp_after,
                    "swing": swing,
                    "abs_swing": abs(swing),
                    "description": describe_ball(cur, wp_before, wp_after),
                }
            )
    if not records:
        return pd.DataFrame()
    ranked = pd.DataFrame(records).sort_values(
        ["abs_swing", "innings", "delivery_index"], ascending=[False, True, True]
    )
    return ranked.head(top_n).reset_index(drop=True)


def all_turning_points(balls: pd.DataFrame, top_n: int = 5) -> pd.DataFrame:
    parts = [
        match_turning_points(group, top_n=top_n)
        for _, group in balls.groupby("match_id", sort=False)
    ]
    parts = [p for p in parts if not p.empty]
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)
