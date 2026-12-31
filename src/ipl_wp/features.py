"""Leakage-free ball-level features.

Every feature on a delivery uses only information available after that
delivery, plus match context computed from *earlier* matches:

* Elo ratings are snapshotted before the match and updated only afterwards.
* Venue par is the shrunk mean of earlier first-innings totals at that ground.
* Momentum looks backward over the current innings only.

The batting side's eventual win is the label. It is never used as a feature.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd

from ipl_wp.config import (
    ELO_K,
    ELO_START,
    MOMENTUM_LEGAL_BALLS,
    REGULATION_BALLS,
    VENUE_LOOKBACK_SEASONS,
    VENUE_SHRINKAGE,
)


def _expected_score(rating_a: float, rating_b: float) -> float:
    return 1.0 / (1.0 + 10 ** ((rating_b - rating_a) / 400.0))


def attach_pre_match_context(matches: pd.DataFrame) -> pd.DataFrame:
    """Add Elo and venue-par columns using only matches played earlier.

    Matches are processed in date order. Ratings update after a completed
    result, including reduced games and ties. No-results do not update Elo.
    Venue par ignores reduced first innings, whose totals are not comparable.
    """
    ordered = matches.sort_values(["date", "match_id"]).reset_index(drop=True)
    ratings: dict[str, float] = defaultdict(lambda: ELO_START)
    # Each venue stores (season, first-innings runs) from earlier matches.
    venue_history: dict[str, list[tuple[int, float]]] = defaultdict(list)
    global_history: list[tuple[int, float]] = []

    elo_bat_first: list[float] = []
    elo_chase: list[float] = []
    venue_par: list[float] = []
    venue_matches_before: list[int] = []

    def _recent(history: list[tuple[int, float]], season: int) -> list[float]:
        floor = season - VENUE_LOOKBACK_SEASONS
        return [runs for past_season, runs in history if past_season >= floor]

    for row in ordered.itertuples(index=False):
        bat_first = row.bat_first
        chase = row.chase_team
        elo_bat_first.append(float(ratings[bat_first]) if bat_first else ELO_START)
        elo_chase.append(float(ratings[chase]) if chase else ELO_START)

        recent_global = _recent(global_history, int(row.season))
        global_mean = float(np.mean(recent_global)) if recent_global else 160.0
        recent_venue = _recent(venue_history[row.venue], int(row.season))
        n_before = len(recent_venue)
        if n_before:
            raw_mean = float(np.mean(recent_venue))
            shrunk = (n_before * raw_mean + VENUE_SHRINKAGE * global_mean) / (
                n_before + VENUE_SHRINKAGE
            )
        else:
            shrunk = global_mean
        venue_par.append(float(shrunk))
        venue_matches_before.append(int(n_before))

        # Update venue history after recording the pre-match value.
        if (
            row.first_innings_runs
            and not row.is_reduced
            and not row.is_no_result
            and row.first_innings_legal_balls >= 60
        ):
            venue_history[row.venue].append((int(row.season), float(row.first_innings_runs)))
            global_history.append((int(row.season), float(row.first_innings_runs)))

        # Elo update after the match. Ties count as half a win each.
        if bat_first and chase and not row.is_no_result:
            ra = float(ratings[bat_first])
            rb = float(ratings[chase])
            if row.is_tie:
                score_a = 0.5
            elif row.winner == bat_first:
                score_a = 1.0
            elif row.winner == chase:
                score_a = 0.0
            else:
                score_a = None
            if score_a is not None:
                ea = _expected_score(ra, rb)
                ratings[bat_first] = ra + ELO_K * (score_a - ea)
                ratings[chase] = rb + ELO_K * ((1.0 - score_a) - (1.0 - ea))

    ordered = ordered.copy()
    ordered["elo_bat_first"] = elo_bat_first
    ordered["elo_chase"] = elo_chase
    ordered["venue_par"] = venue_par
    ordered["venue_matches_before"] = venue_matches_before
    ordered.attrs["final_elo"] = dict(ratings)
    return ordered


def _phase_flags(legal_balls_bowled: int) -> tuple[int, int]:
    is_powerplay = int(legal_balls_bowled <= 36)
    is_death = int(legal_balls_bowled >= 91)
    return is_powerplay, is_death


def _projected_score(
    runs: int,
    legal_balls: int,
    balls_remaining: int,
    wickets_in_hand: int,
    venue_par: float,
) -> float:
    """Blend the current rate with venue par, then shade by wickets in hand."""
    if legal_balls <= 0:
        return float(venue_par)
    current_rr = runs * 6.0 / legal_balls
    venue_rr = venue_par / 20.0
    weight = min(legal_balls / REGULATION_BALLS, 1.0)
    blended_rr = weight * current_rr + (1.0 - weight) * venue_rr
    wicket_factor = 0.55 + 0.45 * (wickets_in_hand / 10.0)
    return float(runs + blended_rr * (balls_remaining / 6.0) * wicket_factor)


def _momentum(history: list[tuple[int, int, bool]], legal_balls_now: int) -> tuple[int, int]:
    """Runs and wickets in the last three overs of legal deliveries.

    ``history`` stores (runs_total, wickets_on_ball, is_legal) for the innings
    so far, including the current delivery. Illegal deliveries contribute runs
    once their surrounding legal-ball window is in range.
    """
    if not history:
        return 0, 0
    window_start = max(legal_balls_now - MOMENTUM_LEGAL_BALLS, 0)
    runs = 0
    wickets = 0
    legal_seen = 0
    for runs_total, wickets_on_ball, is_legal in history:
        # Count a delivery if the legal-ball count after it is inside the window,
        # or if it is an illegal delivery bowled while the window is open.
        in_window = legal_seen >= window_start
        if is_legal:
            legal_seen += 1
            in_window = legal_seen > window_start
        if in_window and legal_balls_now > 0:
            runs += runs_total
            wickets += wickets_on_ball
    return runs, wickets


def build_ball_features(matches: pd.DataFrame, deliveries: pd.DataFrame) -> pd.DataFrame:
    """Return one feature row per regulation delivery, plus innings start states."""
    context = attach_pre_match_context(matches)
    match_lookup = context.set_index("match_id")

    regulation = deliveries.loc[~deliveries["is_super_over"]].copy()
    regulation = regulation.sort_values(
        ["match_id", "innings", "delivery_index"]
    ).reset_index(drop=True)

    feature_rows: list[dict[str, object]] = []

    grouped = regulation.groupby(["match_id", "innings"], sort=False)
    for (match_id, innings), group in grouped:
        if match_id not in match_lookup.index:
            continue
        match = match_lookup.loc[match_id]
        innings = int(innings)
        batting_team = str(group.iloc[0]["batting_team"])
        bowling_team = str(group.iloc[0]["bowling_team"])
        scheduled = int(group.iloc[0]["scheduled_balls"]) or REGULATION_BALLS
        venue_par = float(match["venue_par"])
        if batting_team == match["bat_first"]:
            elo_bat = float(match["elo_bat_first"])
            elo_bowl = float(match["elo_chase"])
        else:
            elo_bat = float(match["elo_chase"])
            elo_bowl = float(match["elo_bat_first"])
        elo_diff = elo_bat - elo_bowl
        toss_winner_is_batting = int(match["toss_winner"] == batting_team)
        toss_decision_bat = int(match["toss_decision"] == "bat")
        batting_team_won = int(bool(match["winner"]) and match["winner"] == batting_team)
        target = int(match["target_runs"]) if innings == 2 else 0
        first_innings_wickets = int(match["first_innings_wickets"])

        def base_row(
            *,
            delivery_index: int,
            ball_label: str,
            batter: str,
            bowler: str,
            runs: int,
            wickets: int,
            legal_balls: int,
            runs_total: int,
            is_wicket: bool,
            is_four: bool,
            is_six: bool,
            is_legal: bool,
            player_out: str,
            wicket_kind: str,
            runs_last_18: int,
            wickets_last_18: int,
        ) -> dict[str, object]:
            balls_remaining = max(scheduled - legal_balls, 0)
            wickets_in_hand = max(10 - wickets, 0)
            current_rr = (runs * 6.0 / legal_balls) if legal_balls else 0.0
            is_powerplay, is_death = _phase_flags(legal_balls)
            runs_needed = max(target - runs, 0) if innings == 2 else 0
            if innings == 2 and balls_remaining > 0:
                required_rr = min(runs_needed * 6.0 / balls_remaining, 36.0)
            elif innings == 2 and runs_needed > 0:
                required_rr = 36.0
            else:
                required_rr = 0.0
            projected = _projected_score(
                runs, legal_balls, balls_remaining, wickets_in_hand, venue_par
            )
            venue_rr = venue_par / 20.0 if venue_par else 8.0
            run_rate_ratio = (current_rr / venue_rr) if legal_balls and venue_rr else 1.0
            expected_so_far = venue_par * (legal_balls / REGULATION_BALLS)
            score_vs_par = runs - expected_so_far
            target_to_par = (target / venue_par) if innings == 2 and venue_par else 0.0
            return {
                "match_id": match_id,
                "season": int(match["season"]),
                "date": match["date"],
                "venue": match["venue"],
                "innings": innings,
                "delivery_index": delivery_index,
                "ball_label": ball_label,
                "batting_team": batting_team,
                "bowling_team": bowling_team,
                "batter": batter,
                "bowler": bowler,
                "runs_total": runs_total,
                "is_legal": is_legal,
                "is_wicket": is_wicket,
                "is_four": is_four,
                "is_six": is_six,
                "player_out": player_out,
                "wicket_kind": wicket_kind,
                "runs": runs,
                "wickets_lost": wickets,
                "wickets_in_hand": wickets_in_hand,
                "legal_balls_bowled": legal_balls,
                "balls_remaining": balls_remaining,
                "scheduled_balls": scheduled,
                "current_run_rate": current_rr,
                "target": target,
                "runs_needed": runs_needed,
                "required_run_rate": required_rr,
                "rrr_minus_crr": required_rr - current_rr,
                "projected_score": projected,
                "venue_par": venue_par,
                "projected_minus_par": projected - venue_par,
                "run_rate_ratio": run_rate_ratio,
                "score_vs_par": score_vs_par,
                "target_to_par": target_to_par,
                "target_minus_venue_par": (target - venue_par) if innings == 2 else 0.0,
                "first_innings_wickets": first_innings_wickets if innings == 2 else wickets,
                "runs_last_18": runs_last_18,
                "wickets_last_18": wickets_last_18,
                "elo_bat": elo_bat,
                "elo_bowl": elo_bowl,
                "elo_diff": elo_diff,
                "toss_winner_is_batting": toss_winner_is_batting,
                "toss_decision_bat": toss_decision_bat,
                "is_powerplay": is_powerplay,
                "is_death": is_death,
                "batting_team_won": batting_team_won,
                "eligible_for_model": bool(match["eligible_for_model"]),
                "winner": match["winner"],
                "bat_first": match["bat_first"],
            }

        # State before any ball of the innings. Useful as the worm-chart origin
        # and as the "before" state for the first delivery's win-probability swing.
        feature_rows.append(
            base_row(
                delivery_index=0,
                ball_label="0.0",
                batter="",
                bowler="",
                runs=0,
                wickets=0,
                legal_balls=0,
                runs_total=0,
                is_wicket=False,
                is_four=False,
                is_six=False,
                is_legal=True,
                player_out="",
                wicket_kind="",
                runs_last_18=0,
                wickets_last_18=0,
            )
        )

        history: list[tuple[int, int, bool]] = []
        for rec in group.itertuples(index=False):
            history.append((int(rec.runs_total), int(rec.wickets_on_ball), bool(rec.is_legal)))
            runs_last_18, wickets_last_18 = _momentum(history, int(rec.legal_balls_after))
            feature_rows.append(
                base_row(
                    delivery_index=int(rec.delivery_index),
                    ball_label=str(rec.ball_label),
                    batter=str(rec.batter),
                    bowler=str(rec.bowler),
                    runs=int(rec.runs_after),
                    wickets=int(rec.wickets_after),
                    legal_balls=int(rec.legal_balls_after),
                    runs_total=int(rec.runs_total),
                    is_wicket=bool(rec.is_wicket),
                    is_four=bool(rec.is_four),
                    is_six=bool(rec.is_six),
                    is_legal=bool(rec.is_legal),
                    player_out=str(rec.player_out),
                    wicket_kind=str(rec.wicket_kind),
                    runs_last_18=runs_last_18,
                    wickets_last_18=wickets_last_18,
                )
            )

    features = pd.DataFrame(feature_rows)
    # Phase label used by evaluation and the dashboard.
    features["phase"] = np.where(
        features["legal_balls_bowled"] <= 36,
        "powerplay",
        np.where(features["legal_balls_bowled"] <= 90, "middle", "death"),
    )
    return features


def split_by_season(features: pd.DataFrame) -> pd.Series:
    """Assign train / val / test from the season. All balls of a match share a split."""
    from ipl_wp.config import TEST_SEASONS_START, TRAIN_SEASONS_END, VAL_SEASON

    split = pd.Series("unused", index=features.index, dtype="object")
    split.loc[features["season"] <= TRAIN_SEASONS_END] = "train"
    split.loc[features["season"] == VAL_SEASON] = "val"
    split.loc[features["season"] >= TEST_SEASONS_START] = "test"
    return split


def latest_elo_table(matches_with_context: pd.DataFrame) -> pd.DataFrame:
    """Replay Elo through the last match and return the closing ratings."""
    # attach_pre_match_context stores pre-match ratings; replay updates here.
    ratings: dict[str, float] = defaultdict(lambda: ELO_START)
    ordered = matches_with_context.sort_values(["date", "match_id"])
    for row in ordered.itertuples(index=False):
        bat_first = row.bat_first
        chase = row.chase_team
        if not bat_first or not chase or row.is_no_result:
            continue
        ra = float(ratings[bat_first])
        rb = float(ratings[chase])
        if row.is_tie:
            score_a = 0.5
        elif row.winner == bat_first:
            score_a = 1.0
        elif row.winner == chase:
            score_a = 0.0
        else:
            continue
        ea = _expected_score(ra, rb)
        ratings[bat_first] = ra + ELO_K * (score_a - ea)
        ratings[chase] = rb + ELO_K * ((1.0 - score_a) - (1.0 - ea))
    table = pd.DataFrame(
        [{"team": team, "elo": rating} for team, rating in sorted(ratings.items())]
    )
    return table


def latest_venue_pars(matches_with_context: pd.DataFrame) -> pd.DataFrame:
    """Closing shrunk venue pars, for the what-if simulator."""
    history: dict[str, list[tuple[int, float]]] = defaultdict(list)
    global_history: list[tuple[int, float]] = []
    last_season = int(matches_with_context["season"].max())
    for row in matches_with_context.itertuples(index=False):
        if (
            row.first_innings_runs
            and not row.is_reduced
            and not row.is_no_result
            and row.first_innings_legal_balls >= 60
        ):
            history[row.venue].append((int(row.season), float(row.first_innings_runs)))
            global_history.append((int(row.season), float(row.first_innings_runs)))
    floor = last_season - VENUE_LOOKBACK_SEASONS + 1
    recent_global = [runs for season, runs in global_history if season >= floor]
    global_mean = float(np.mean(recent_global)) if recent_global else 160.0
    rows = []
    for venue, items in sorted(history.items()):
        recent = [runs for season, runs in items if season >= floor]
        n = len(recent)
        if n:
            raw_mean = float(np.mean(recent))
            shrunk = (n * raw_mean + VENUE_SHRINKAGE * global_mean) / (n + VENUE_SHRINKAGE)
        else:
            shrunk = global_mean
        rows.append({"venue": venue, "venue_par": shrunk, "matches": n})
    return pd.DataFrame(rows)
