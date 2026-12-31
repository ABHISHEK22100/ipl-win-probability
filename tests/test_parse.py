"""Parsing edge cases: legal balls, wickets, reduced matches, and names."""

from __future__ import annotations

import json
from pathlib import Path

from ipl_wp.parse import counts_as_wicket, is_legal_delivery, parse_match_file, season_year
from ipl_wp.teams import canonical_team
from ipl_wp.venues import canonical_venue

FIXTURES = Path(__file__).parent / "fixtures"


def test_wide_and_noball_are_not_legal() -> None:
    assert is_legal_delivery({"wides": 1}) is False
    assert is_legal_delivery({"noballs": 1}) is False
    assert is_legal_delivery({"byes": 1}) is True
    assert is_legal_delivery({"legbyes": 2}) is True
    assert is_legal_delivery(None) is True


def test_retired_hurt_is_not_a_wicket() -> None:
    assert counts_as_wicket("retired hurt") is False
    assert counts_as_wicket("caught") is True
    assert counts_as_wicket("run out") is True
    assert counts_as_wicket("retired out") is True


def test_season_year_uses_match_date() -> None:
    assert season_year("2007/08", "2008-04-18") == 2008
    assert season_year("2020/21", "2020-09-19") == 2020
    assert season_year(2019, "2019-05-12") == 2019


def test_franchise_and_venue_aliases() -> None:
    assert canonical_team("Delhi Daredevils") == "Delhi Capitals"
    assert canonical_team("Kings XI Punjab") == "Punjab Kings"
    assert canonical_team("Royal Challengers Bangalore") == "Royal Challengers Bengaluru"
    assert canonical_team("Deccan Chargers") == "Deccan Chargers"
    assert canonical_venue("Feroz Shah Kotla, Delhi") == "Arun Jaitley Stadium, Delhi"
    assert canonical_venue("M Chinnaswamy Stadium, Bangalore") == "M Chinnaswamy Stadium, Bengaluru"


def _write_match(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def _base_info(**overrides: object) -> dict:
    info = {
        "season": 2019,
        "dates": ["2019-04-01"],
        "teams": ["Delhi Daredevils", "Kings XI Punjab"],
        "venue": "Feroz Shah Kotla, Delhi",
        "city": "Delhi",
        "toss": {"winner": "Delhi Daredevils", "decision": "bat"},
        "outcome": {"winner": "Delhi Daredevils", "by": {"runs": 5}},
        "overs": 20,
        "balls_per_over": 6,
        "event": {"name": "Indian Premier League"},
    }
    info.update(overrides)
    return info


def test_legal_ball_count_skips_wides_and_noballs(tmp_path: Path) -> None:
    payload = {
        "info": _base_info(),
        "innings": [
            {
                "team": "Delhi Daredevils",
                "overs": [
                    {
                        "over": 0,
                        "deliveries": [
                            {
                                "actual_delivery": "0.1",
                                "batter": "A",
                                "bowler": "B",
                                "non_striker": "C",
                                "runs": {"batter": 0, "extras": 1, "total": 1},
                                "extras": {"wides": 1},
                            },
                            {
                                "actual_delivery": "0.1",
                                "batter": "A",
                                "bowler": "B",
                                "non_striker": "C",
                                "runs": {"batter": 1, "extras": 1, "total": 2},
                                "extras": {"noballs": 1},
                            },
                            {
                                "actual_delivery": "0.1",
                                "batter": "A",
                                "bowler": "B",
                                "non_striker": "C",
                                "runs": {"batter": 4, "extras": 0, "total": 4},
                            },
                            {
                                "actual_delivery": "0.2",
                                "batter": "A",
                                "bowler": "B",
                                "non_striker": "C",
                                "runs": {"batter": 0, "extras": 0, "total": 0},
                                "wickets": [{"kind": "retired hurt", "player_out": "A"}],
                            },
                            {
                                "actual_delivery": "0.3",
                                "batter": "C",
                                "bowler": "B",
                                "non_striker": "D",
                                "runs": {"batter": 0, "extras": 0, "total": 0},
                                "wickets": [{"kind": "bowled", "player_out": "C"}],
                            },
                        ],
                    }
                ],
            },
            {
                "team": "Kings XI Punjab",
                "target": {"overs": 20, "runs": 8},
                "overs": [
                    {
                        "over": 0,
                        "deliveries": [
                            {
                                "actual_delivery": "0.1",
                                "batter": "E",
                                "bowler": "F",
                                "non_striker": "G",
                                "runs": {"batter": 1, "extras": 0, "total": 1},
                            }
                        ],
                    }
                ],
            },
        ],
    }
    path = tmp_path / "1001.json"
    _write_match(path, payload)
    match, deliveries = parse_match_file(path)

    first = [row for row in deliveries if row["innings"] == 1]
    assert [row["is_legal"] for row in first] == [False, False, True, True, True]
    assert first[-1]["legal_balls_after"] == 3
    assert first[0]["ball_label"] == "0.1 wd"
    assert first[1]["ball_label"] == "0.1 nb"
    assert first[2]["ball_label"] == "0.1"
    # Retired hurt does not add a wicket; the later bowled dismissal does.
    assert first[3]["wickets_after"] == 0
    assert first[4]["wickets_after"] == 1
    assert match["team1"] == "Delhi Capitals"
    assert match["venue"] == "Arun Jaitley Stadium, Delhi"
    assert match["eligible_for_model"] is True


def test_reduced_target_is_flagged_even_without_dl_method(tmp_path: Path) -> None:
    payload = {
        "info": _base_info(outcome={"winner": "Kings XI Punjab", "by": {"wickets": 3}}),
        "innings": [
            {
                "team": "Delhi Daredevils",
                "overs": [
                    {
                        "over": 0,
                        "deliveries": [
                            {
                                "batter": "A",
                                "bowler": "B",
                                "non_striker": "C",
                                "runs": {"batter": 1, "extras": 0, "total": 1},
                            }
                        ],
                    }
                ],
            },
            {
                "team": "Kings XI Punjab",
                "target": {"overs": 16, "runs": 120},
                "overs": [
                    {
                        "over": 0,
                        "deliveries": [
                            {
                                "batter": "E",
                                "bowler": "F",
                                "non_striker": "G",
                                "runs": {"batter": 1, "extras": 0, "total": 1},
                            }
                        ],
                    }
                ],
            },
        ],
    }
    path = tmp_path / "1002.json"
    _write_match(path, payload)
    match, deliveries = parse_match_file(path)
    assert match["is_reduced"] is True
    assert match["is_dl"] is False
    assert match["eligible_for_model"] is False
    assert match["exclusion_reason"] == "reduced_overs"
    chase = [row for row in deliveries if row["innings"] == 2]
    assert chase[0]["scheduled_balls"] == 96


def test_super_over_is_flagged_and_tie_is_excluded(tmp_path: Path) -> None:
    payload = {
        "info": _base_info(
            outcome={"result": "tie", "eliminator": "Kings XI Punjab"},
        ),
        "innings": [
            {
                "team": "Delhi Daredevils",
                "overs": [
                    {
                        "over": 0,
                        "deliveries": [
                            {
                                "batter": "A",
                                "bowler": "B",
                                "non_striker": "C",
                                "runs": {"batter": 1, "extras": 0, "total": 1},
                            }
                        ],
                    }
                ],
            },
            {
                "team": "Kings XI Punjab",
                "target": {"overs": 20, "runs": 2},
                "overs": [
                    {
                        "over": 0,
                        "deliveries": [
                            {
                                "batter": "E",
                                "bowler": "F",
                                "non_striker": "G",
                                "runs": {"batter": 1, "extras": 0, "total": 1},
                            }
                        ],
                    }
                ],
            },
            {
                "team": "Kings XI Punjab",
                "super_over": True,
                "overs": [
                    {
                        "over": 0,
                        "deliveries": [
                            {
                                "batter": "E",
                                "bowler": "F",
                                "non_striker": "G",
                                "runs": {"batter": 6, "extras": 0, "total": 6},
                            }
                        ],
                    }
                ],
            },
        ],
    }
    path = tmp_path / "1003.json"
    _write_match(path, payload)
    match, deliveries = parse_match_file(path)
    assert match["is_tie"] is True
    assert match["decided_by_super_over"] is True
    assert match["winner"] == "Punjab Kings"
    assert match["eligible_for_model"] is False
    assert any(row["is_super_over"] for row in deliveries)
