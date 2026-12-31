"""Leakage checks and season splits."""

from __future__ import annotations

import pandas as pd

from ipl_wp.features import attach_pre_match_context, build_ball_features, split_by_season


def _matches() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "match_id": "m1",
                "season": 2021,
                "date": "2021-04-01",
                "venue": "Test Ground",
                "bat_first": "Mumbai Indians",
                "chase_team": "Chennai Super Kings",
                "winner": "Mumbai Indians",
                "toss_winner": "Mumbai Indians",
                "toss_decision": "bat",
                "first_innings_runs": 180,
                "first_innings_wickets": 5,
                "first_innings_legal_balls": 120,
                "target_runs": 181,
                "is_reduced": False,
                "is_no_result": False,
                "is_tie": False,
                "eligible_for_model": True,
            },
            {
                "match_id": "m2",
                "season": 2021,
                "date": "2021-04-10",
                "venue": "Test Ground",
                "bat_first": "Chennai Super Kings",
                "chase_team": "Mumbai Indians",
                "winner": "Chennai Super Kings",
                "toss_winner": "Chennai Super Kings",
                "toss_decision": "bat",
                "first_innings_runs": 100,
                "first_innings_wickets": 8,
                "first_innings_legal_balls": 120,
                "target_runs": 101,
                "is_reduced": False,
                "is_no_result": False,
                "is_tie": False,
                "eligible_for_model": True,
            },
        ]
    )


def _delivery(match_id: str, innings: int, batting: str, bowling: str, runs: int) -> dict:
    return {
        "match_id": match_id,
        "innings": innings,
        "is_super_over": False,
        "batting_team": batting,
        "bowling_team": bowling,
        "delivery_index": 1,
        "ball_label": "0.1",
        "batter": "Batter",
        "bowler": "Bowler",
        "runs_total": runs,
        "is_legal": True,
        "is_wicket": False,
        "is_four": False,
        "is_six": False,
        "player_out": "",
        "wicket_kind": "",
        "wickets_on_ball": 0,
        "runs_after": runs,
        "wickets_after": 0,
        "legal_balls_after": 1,
        "scheduled_balls": 120,
    }


def test_venue_par_ignores_the_current_and_future_match() -> None:
    context = attach_pre_match_context(_matches())
    first = context.loc[context["match_id"] == "m1"].iloc[0]
    second = context.loc[context["match_id"] == "m2"].iloc[0]
    # The first match at a ground has no venue history, so it receives the default par.
    assert first["venue_matches_before"] == 0
    assert first["venue_par"] == 160.0
    # The second match may use the first total, and must not use its own total of 100.
    assert second["venue_matches_before"] == 1
    assert second["venue_par"] != 100.0
    assert second["venue_par"] > 160.0


def test_elo_is_snapshotted_before_the_match() -> None:
    context = attach_pre_match_context(_matches())
    first = context.loc[context["match_id"] == "m1"].iloc[0]
    second = context.loc[context["match_id"] == "m2"].iloc[0]
    assert first["elo_bat_first"] == 1500.0
    assert first["elo_chase"] == 1500.0
    # Mumbai won the first match, so Chennai's rating must have moved before match two.
    assert second["elo_bat_first"] < 1500.0
    assert second["elo_chase"] > 1500.0


def test_features_do_not_include_the_label_as_an_input() -> None:
    deliveries = pd.DataFrame(
        [
            _delivery("m1", 1, "Mumbai Indians", "Chennai Super Kings", 1),
            _delivery("m1", 2, "Chennai Super Kings", "Mumbai Indians", 1),
            _delivery("m2", 1, "Chennai Super Kings", "Mumbai Indians", 1),
            _delivery("m2", 2, "Mumbai Indians", "Chennai Super Kings", 1),
        ]
    )
    features = build_ball_features(_matches(), deliveries)
    assert "winner" in features.columns
    from ipl_wp.config import INNINGS1_FEATURES, INNINGS2_FEATURES

    leaked = {"winner", "batting_team_won", "win_prob_batting"}
    assert leaked.isdisjoint(INNINGS1_FEATURES)
    assert leaked.isdisjoint(INNINGS2_FEATURES)
    chase = features.loc[(features["match_id"] == "m1") & (features["innings"] == 2)]
    after = chase.loc[chase["delivery_index"] == 1].iloc[0]
    assert after["runs_needed"] == 180
    assert after["balls_remaining"] == 119


def test_season_split_keeps_a_match_together() -> None:
    features = pd.DataFrame(
        {
            "match_id": ["a", "a", "b", "c"],
            "season": [2022, 2022, 2023, 2024],
        }
    )
    split = split_by_season(features)
    assert set(split.loc[features["match_id"] == "a"]) == {"train"}
    assert set(split.loc[features["match_id"] == "b"]) == {"val"}
    assert set(split.loc[features["match_id"] == "c"]) == {"test"}
