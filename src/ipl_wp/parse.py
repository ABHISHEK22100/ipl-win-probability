"""Parse Cricsheet IPL JSON into match and delivery tables.

Design choices
--------------
* Every delivery is kept, including wides and no-balls. A delivery is legal
  only when it is neither a wide nor a no-ball. Legal-ball counts, overs, and
  balls remaining are derived from that flag, never from the over index alone.
* Retired hurt does not count as a wicket. Every other dismissal kind does.
* Super-over innings are parsed and flagged. They are excluded from the
  win-probability model because a one-over shoot-out is a different contest.
* A match is *reduced* when the outcome method is D/L, or when the chase
  target allots fewer than 20 overs. Several rain-affected IPL games have a
  revised target without a D/L tag in Cricsheet; those are flagged too.
* Reduced, tied, and no-result matches stay in the parsed tables so the
  explorer can show them, but they are marked ineligible for model training.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from ipl_wp.config import BALLS_PER_OVER, REGULATION_BALLS, REGULATION_OVERS
from ipl_wp.teams import canonical_team
from ipl_wp.venues import canonical_venue

# Retired hurt is not a dismissal: the batter may return.
NON_DISMISSAL_KINDS = frozenset({"retired hurt"})


def is_legal_delivery(extras: dict[str, Any] | None) -> bool:
    """Wides and no-balls do not consume a legal ball."""
    if not extras:
        return True
    return not (extras.get("wides", 0) or extras.get("noballs", 0))


def counts_as_wicket(kind: str) -> bool:
    return kind not in NON_DISMISSAL_KINDS


def season_year(season: Any, date: str) -> int:
    """Map Cricsheet season labels onto the calendar year of the IPL edition.

    Labels such as ``2007/08`` and ``2020/21`` are awkward to sort. The match
    date already identifies the edition, including the 2008 and 2020 seasons.
    """
    if date:
        return int(str(date)[:4])
    text = str(season)
    if "/" in text:
        start, end = text.split("/", 1)
        if len(end) == 2:
            return int(start[:2] + end)
        return int(end)
    return int(text)


def _innings_target_overs(innings: dict[str, Any]) -> float | None:
    target = innings.get("target") or {}
    if "overs" in target:
        return float(target["overs"])
    return None


def classify_match(info: dict[str, Any], innings: list[dict[str, Any]]) -> dict[str, Any]:
    """Return outcome flags used to include or exclude a match from modelling."""
    outcome = info.get("outcome") or {}
    method = outcome.get("method")
    result = outcome.get("result")
    is_tie = result == "tie"
    is_no_result = result == "no result"
    is_dl = method == "D/L"
    decided_by_super_over = bool(outcome.get("eliminator")) or any(
        bool(inn.get("super_over")) for inn in innings
    )

    regulation = [inn for inn in innings if not inn.get("super_over")]
    target_overs = None
    if len(regulation) >= 2:
        target_overs = _innings_target_overs(regulation[1])

    # Cricsheet stores scheduled overs as 20 even when rain cuts the game.
    # The revised target is the reliable signal.
    reduced_target = target_overs is not None and target_overs < REGULATION_OVERS
    is_reduced = bool(is_dl or reduced_target)

    winner = outcome.get("winner") or outcome.get("eliminator")
    exclusion_reason = ""
    if is_no_result:
        exclusion_reason = "no_result"
    elif is_tie:
        exclusion_reason = "tie"
    elif is_reduced:
        exclusion_reason = "reduced_overs"
    elif len(regulation) < 2:
        exclusion_reason = "incomplete"
    elif winner is None:
        exclusion_reason = "missing_winner"

    return {
        "winner_raw": winner,
        "method": method or "",
        "result": result or "winner",
        "is_tie": is_tie,
        "is_no_result": is_no_result,
        "is_dl": is_dl,
        "is_reduced": is_reduced,
        "decided_by_super_over": decided_by_super_over,
        "target_overs": target_overs,
        "eligible_for_model": exclusion_reason == "",
        "exclusion_reason": exclusion_reason,
    }


def parse_delivery_stream(
    match_id: str,
    innings_number: int,
    innings: dict[str, Any],
    batting_team: str,
    bowling_team: str,
    scheduled_balls: int,
) -> list[dict[str, Any]]:
    """Flatten one innings into delivery rows with running score state."""
    rows: list[dict[str, Any]] = []
    runs = 0
    wickets = 0
    legal_balls = 0
    delivery_index = 0

    for over in innings.get("overs", []):
        over_number = int(over["over"])  # 0-indexed in Cricsheet
        for delivery in over.get("deliveries", []):
            delivery_index += 1
            extras = delivery.get("extras") or {}
            legal = is_legal_delivery(extras)
            runs_total = int(delivery["runs"]["total"])
            runs_batter = int(delivery["runs"]["batter"])
            runs_extras = int(delivery["runs"]["extras"])

            wickets_on_ball = 0
            player_out = ""
            wicket_kind = ""
            for wicket in delivery.get("wickets") or []:
                kind = str(wicket.get("kind", ""))
                if counts_as_wicket(kind):
                    wickets_on_ball += 1
                    # Keep the first counted dismissal for the commentary line.
                    if not player_out:
                        player_out = str(wicket.get("player_out", ""))
                        wicket_kind = kind
                elif not wicket_kind:
                    player_out = str(wicket.get("player_out", ""))
                    wicket_kind = kind

            if legal:
                legal_balls += 1
            runs += runs_total
            wickets += wickets_on_ball

            # Legal deliveries are labelled by the legal ball just completed.
            # Wides and no-balls keep the upcoming legal-ball number, because
            # they are rebowled and do not advance the over.
            ball_number = legal_balls if legal else legal_balls + 1
            if ball_number <= 0:
                display_over, display_ball = 0, 1
            else:
                display_over = (ball_number - 1) // BALLS_PER_OVER
                display_ball = (ball_number - 1) % BALLS_PER_OVER + 1
            ball_label = f"{display_over}.{display_ball}"
            if not legal:
                if extras.get("wides"):
                    ball_label = f"{ball_label} wd"
                elif extras.get("noballs"):
                    ball_label = f"{ball_label} nb"

            rows.append(
                {
                    "match_id": match_id,
                    "innings": innings_number,
                    "is_super_over": bool(innings.get("super_over")),
                    "batting_team": batting_team,
                    "bowling_team": bowling_team,
                    "delivery_index": delivery_index,
                    "over_number": over_number,
                    "actual_delivery": str(delivery.get("actual_delivery", "")),
                    "ball_label": ball_label,
                    "batter": delivery.get("batter", ""),
                    "bowler": delivery.get("bowler", ""),
                    "non_striker": delivery.get("non_striker", ""),
                    "runs_batter": runs_batter,
                    "runs_extras": runs_extras,
                    "runs_total": runs_total,
                    "extras_wides": int(extras.get("wides", 0) or 0),
                    "extras_noballs": int(extras.get("noballs", 0) or 0),
                    "extras_byes": int(extras.get("byes", 0) or 0),
                    "extras_legbyes": int(extras.get("legbyes", 0) or 0),
                    "extras_penalty": int(extras.get("penalty", 0) or 0),
                    "is_legal": legal,
                    "is_wicket": wickets_on_ball > 0,
                    "wickets_on_ball": wickets_on_ball,
                    "wicket_kind": wicket_kind,
                    "player_out": player_out,
                    "is_four": runs_batter == 4 and not bool(delivery["runs"].get("non_boundary")),
                    "is_six": runs_batter == 6 and not bool(delivery["runs"].get("non_boundary")),
                    "runs_after": runs,
                    "wickets_after": wickets,
                    "legal_balls_after": legal_balls,
                    "scheduled_balls": scheduled_balls,
                    "balls_remaining_after": max(scheduled_balls - legal_balls, 0),
                }
            )
    return rows


def parse_match_file(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Parse one Cricsheet JSON file into a match record and delivery rows."""
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)

    info = payload["info"]
    innings_list: list[dict[str, Any]] = payload.get("innings") or []
    match_id = path.stem
    date = str((info.get("dates") or [""])[0])
    flags = classify_match(info, innings_list)

    teams = [canonical_team(t) for t in info.get("teams", [])]
    toss = info.get("toss") or {}
    toss_winner = canonical_team(str(toss.get("winner", ""))) if toss.get("winner") else ""
    winner = canonical_team(str(flags["winner_raw"])) if flags["winner_raw"] else ""

    regulation = [inn for inn in innings_list if not inn.get("super_over")]
    bat_first = canonical_team(regulation[0]["team"]) if regulation else ""
    chase_team = canonical_team(regulation[1]["team"]) if len(regulation) >= 2 else ""

    venue_raw = str(info.get("venue", ""))
    by = (info.get("outcome") or {}).get("by") or {}

    deliveries: list[dict[str, Any]] = []
    first_innings_runs = 0
    first_innings_wickets = 0
    first_innings_legal_balls = 0
    target_runs: int | None = None

    regulation_index = 0
    for innings in innings_list:
        batting_team = canonical_team(innings["team"])
        bowling_team = next((t for t in teams if t != batting_team), "")
        if innings.get("super_over"):
            scheduled = BALLS_PER_OVER
            innings_number = 3  # super overs share a flag; number is not 1 or 2
        else:
            regulation_index += 1
            innings_number = regulation_index
            target = innings.get("target") or {}
            if innings_number == 2 and "runs" in target:
                target_runs = int(target["runs"])
                target_overs = float(target.get("overs", REGULATION_OVERS))
                scheduled = int(round(target_overs * BALLS_PER_OVER))
            elif flags["is_reduced"] and innings_number == 1:
                # First innings of a reduced game: scheduled length is unknown
                # until the revision. Use regulation length for the raw table;
                # these matches are excluded from the model.
                scheduled = REGULATION_BALLS
            else:
                scheduled = REGULATION_BALLS

        rows = parse_delivery_stream(
            match_id=match_id,
            innings_number=innings_number,
            innings=innings,
            batting_team=batting_team,
            bowling_team=bowling_team,
            scheduled_balls=scheduled,
        )
        deliveries.extend(rows)
        if innings_number == 1 and rows:
            first_innings_runs = int(rows[-1]["runs_after"])
            first_innings_wickets = int(rows[-1]["wickets_after"])
            first_innings_legal_balls = int(rows[-1]["legal_balls_after"])

    if target_runs is None and first_innings_runs and len(regulation) >= 2:
        target_runs = first_innings_runs + 1

    event = info.get("event") or {}
    match = {
        "match_id": match_id,
        "season_label": str(info.get("season", "")),
        "season": season_year(info.get("season"), date),
        "date": date,
        "venue_raw": venue_raw,
        "venue": canonical_venue(venue_raw),
        "city": str(info.get("city", "") or ""),
        "team1": teams[0] if teams else "",
        "team2": teams[1] if len(teams) > 1 else "",
        "toss_winner": toss_winner,
        "toss_decision": str(toss.get("decision", "")),
        "bat_first": bat_first,
        "chase_team": chase_team,
        "winner": winner,
        "win_by_runs": int(by["runs"]) if "runs" in by else 0,
        "win_by_wickets": int(by["wickets"]) if "wickets" in by else 0,
        "stage": str(event.get("stage", "") or ""),
        "match_number": event.get("match_number"),
        "first_innings_runs": first_innings_runs,
        "first_innings_wickets": first_innings_wickets,
        "first_innings_legal_balls": first_innings_legal_balls,
        "target_runs": target_runs if target_runs is not None else 0,
        "player_of_match": ", ".join(info.get("player_of_match") or []),
        **{k: flags[k] for k in flags if k != "winner_raw"},
    }
    return match, deliveries


def parse_directory(json_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Parse every match JSON file in ``json_dir``."""
    matches: list[dict[str, Any]] = []
    deliveries: list[dict[str, Any]] = []
    paths = sorted(p for p in json_dir.glob("*.json") if p.name[0].isdigit())
    if not paths:
        raise FileNotFoundError(f"No match JSON files found in {json_dir}")
    for path in paths:
        match, rows = parse_match_file(path)
        matches.append(match)
        deliveries.extend(rows)
    matches_df = pd.DataFrame(matches).sort_values(["date", "match_id"]).reset_index(drop=True)
    deliveries_df = pd.DataFrame(deliveries)
    return matches_df, deliveries_df
