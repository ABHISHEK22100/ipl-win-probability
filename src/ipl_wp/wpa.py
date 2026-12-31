"""Win Probability Added, credited to batter and bowler.

On each delivery, WPA is the change in the batting side's win probability.
The batter receives that change. The bowler receives the opposite change,
because a fall in the batting side's chances is a gain for the bowling side.

Caveats, which the dashboard repeats:
* WPA is situation-weighted. A six in a tight chase is worth more than a six
  when the match is already decided.
* It is not a pure skill measure and it inherits any bias in the probability
  model.
* Run-outs and extras still move the probability; credit follows the batter
  and bowler named on the delivery.
"""

from __future__ import annotations

import pandas as pd

from ipl_wp.config import WPA_MIN_BALLS


def delivery_wpa(balls: pd.DataFrame) -> pd.DataFrame:
    """Attach batter and bowler WPA to regulation deliveries."""
    frame = balls.sort_values(["match_id", "innings", "delivery_index"]).copy()
    frame["wp_before"] = frame.groupby(["match_id", "innings"])["win_prob_batting"].shift(1)
    played = frame.loc[frame["delivery_index"] > 0].copy()
    played["wpa_batter"] = played["win_prob_batting"] - played["wp_before"]
    played["wpa_bowler"] = -played["wpa_batter"]
    return played


def _leaderboard(
    played: pd.DataFrame,
    player_col: str,
    wpa_col: str,
    balls_mask: pd.Series,
    min_balls: int,
) -> pd.DataFrame:
    subset = played.loc[balls_mask].copy()
    grouped = subset.groupby(player_col, as_index=False).agg(
        wpa=(wpa_col, "sum"),
        balls=(player_col, "size"),
        matches=("match_id", "nunique"),
    )
    grouped = grouped.loc[grouped["balls"] >= min_balls].copy()
    grouped["wpa_per_ball"] = grouped["wpa"] / grouped["balls"]
    grouped = grouped.sort_values(["wpa", "wpa_per_ball"], ascending=False).reset_index(drop=True)
    grouped.insert(0, "rank", grouped.index + 1)
    return grouped.rename(columns={player_col: "player"})


def batter_leaderboard(
    played: pd.DataFrame, min_balls: int = WPA_MIN_BALLS
) -> pd.DataFrame:
    # Every delivery names a batter, including wides.
    mask = played["batter"].astype(str).str.len() > 0
    return _leaderboard(played, "batter", "wpa_batter", mask, min_balls)


def bowler_leaderboard(
    played: pd.DataFrame, min_balls: int = WPA_MIN_BALLS
) -> pd.DataFrame:
    # Bowler workload uses legal deliveries only.
    mask = played["is_legal"] & (played["bowler"].astype(str).str.len() > 0)
    # WPA still includes wides and no-balls charged to the bowler, but the
    # minimum-balls filter counts legal balls. Build WPA on all deliveries,
    # then filter players by legal-ball count.
    all_deliveries = played.loc[played["bowler"].astype(str).str.len() > 0]
    wpa = all_deliveries.groupby("bowler", as_index=False).agg(
        wpa=("wpa_bowler", "sum"),
        matches=("match_id", "nunique"),
    )
    legal_counts = (
        played.loc[mask].groupby("bowler", as_index=False).size().rename(columns={"size": "balls"})
    )
    merged = wpa.merge(legal_counts, on="bowler", how="left")
    merged["balls"] = merged["balls"].fillna(0).astype(int)
    merged = merged.loc[merged["balls"] >= min_balls].copy()
    merged["wpa_per_ball"] = merged["wpa"] / merged["balls"]
    merged = merged.sort_values(["wpa", "wpa_per_ball"], ascending=False).reset_index(drop=True)
    merged.insert(0, "rank", merged.index + 1)
    return merged.rename(columns={"bowler": "player"})


def season_leaderboards(played: pd.DataFrame, min_balls: int = 120) -> pd.DataFrame:
    """Season boards use a lower minimum because one season is a short sample."""
    rows: list[pd.DataFrame] = []
    for season, group in played.groupby("season"):
        bat = batter_leaderboard(group, min_balls=min_balls)
        bat["role"] = "batter"
        bat["season"] = int(season)
        bowl = bowler_leaderboard(group, min_balls=min_balls)
        bowl["role"] = "bowler"
        bowl["season"] = int(season)
        rows.extend([bat, bowl])
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)
