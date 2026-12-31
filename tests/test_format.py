"""Result and commentary text uses singular nouns for a count of one."""

import pandas as pd

from ipl_wp.format import count_noun
from ipl_wp.turning import describe_ball


def test_count_noun_runs_and_wickets() -> None:
    assert count_noun(1, "run") == "1 run"
    assert count_noun(0, "run") == "0 runs"
    assert count_noun(6, "run") == "6 runs"
    assert count_noun(1, "wicket") == "1 wicket"
    assert count_noun(7, "wicket") == "7 wickets"


def test_turning_point_uses_singular_run() -> None:
    row = pd.Series(
        {
            "ball_label": "18.6",
            "batting_team": "Chennai Super Kings",
            "is_wicket": False,
            "player_out": "",
            "is_six": False,
            "is_four": False,
            "runs_total": 1,
            "batter": "RA Jadeja",
        }
    )
    text = describe_ball(row, 0.40, 0.42)
    assert "1 run from RA Jadeja" in text
    assert "1 runs" not in text
