"""What-if scenario features stay inside cricket bounds."""

from ipl_wp.scenario import chase_scenario


def test_chase_scenario_terminal_and_required_rate() -> None:
    live = chase_scenario(
        runs_needed=54,
        balls_remaining=36,
        wickets_in_hand=6,
        target=180,
        venue_par=170.0,
        elo_diff=10.0,
    )
    assert live.loc[0, "runs"] == 126
    assert live.loc[0, "legal_balls_bowled"] == 84
    assert abs(live.loc[0, "required_run_rate"] - 9.0) < 1e-9

    done = chase_scenario(
        runs_needed=0,
        balls_remaining=10,
        wickets_in_hand=4,
        target=160,
        venue_par=160.0,
        elo_diff=0.0,
    )
    assert done.loc[0, "required_run_rate"] == 0.0
