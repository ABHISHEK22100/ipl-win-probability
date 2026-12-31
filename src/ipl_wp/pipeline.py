"""End-to-end pipeline: parse, featurise, train, score, and write artefacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from ipl_wp.config import ARTIFACTS_DIR, RAW_JSON_DIR
from ipl_wp.download import download_ipl_json
from ipl_wp.evaluate import comparison_table, evaluate_frame
from ipl_wp.explain import global_importance
from ipl_wp.features import (
    attach_pre_match_context,
    build_ball_features,
    latest_elo_table,
    latest_venue_pars,
    split_by_season,
)
from ipl_wp.models import WinProbabilityModel, heuristic_predict, train_models
from ipl_wp.parse import parse_directory
from ipl_wp.turning import all_turning_points
from ipl_wp.wpa import (
    batter_leaderboard,
    bowler_leaderboard,
    delivery_wpa,
    season_leaderboards,
)


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")


def run_parse(json_dir: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    source = json_dir or RAW_JSON_DIR
    if not source.exists():
        download_ipl_json()
        source = RAW_JSON_DIR
    matches, deliveries = parse_directory(source)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    matches.to_parquet(ARTIFACTS_DIR / "matches.parquet", index=False)
    deliveries.to_parquet(ARTIFACTS_DIR / "deliveries.parquet", index=False)
    summary = {
        "matches": int(len(matches)),
        "deliveries": int(len(deliveries)),
        "seasons": sorted(int(s) for s in matches["season"].unique()),
        "season_min": int(matches["season"].min()),
        "season_max": int(matches["season"].max()),
        "eligible_matches": int(matches["eligible_for_model"].sum()),
        "reduced_matches": int(matches["is_reduced"].sum()),
        "dl_matches": int(matches["is_dl"].sum()),
        "ties": int(matches["is_tie"].sum()),
        "no_results": int(matches["is_no_result"].sum()),
        "date_min": str(matches["date"].min()),
        "date_max": str(matches["date"].max()),
    }
    _write_json(ARTIFACTS_DIR / "data_summary.json", summary)
    return matches, deliveries


def run_train() -> WinProbabilityModel:
    matches = pd.read_parquet(ARTIFACTS_DIR / "matches.parquet")
    deliveries = pd.read_parquet(ARTIFACTS_DIR / "deliveries.parquet")
    features = build_ball_features(matches, deliveries)
    features["split"] = split_by_season(features)
    model = train_models(features)

    features["p_heuristic"] = heuristic_predict(features)
    features["p_logistic"] = model.predict_logistic(features)
    features["p_lightgbm_raw"] = model.predict_raw(features)
    features["win_prob_batting"] = model.predict(features)
    features["win_prob_bat_first"] = features.apply(
        lambda r: r["win_prob_batting"]
        if r["batting_team"] == r["bat_first"]
        else 1.0 - r["win_prob_batting"],
        axis=1,
    )

    # Persist a lean ball table for the dashboard. Full delivery detail stays
    # in deliveries.parquet for anyone who wants to rebuild features.
    keep = [
        "match_id",
        "season",
        "date",
        "venue",
        "innings",
        "delivery_index",
        "ball_label",
        "batting_team",
        "bowling_team",
        "batter",
        "bowler",
        "runs_total",
        "is_legal",
        "is_wicket",
        "is_four",
        "is_six",
        "player_out",
        "wicket_kind",
        "runs",
        "wickets_lost",
        "wickets_in_hand",
        "legal_balls_bowled",
        "balls_remaining",
        "current_run_rate",
        "target",
        "runs_needed",
        "required_run_rate",
        "rrr_minus_crr",
        "projected_score",
        "venue_par",
        "projected_minus_par",
        "run_rate_ratio",
        "score_vs_par",
        "target_to_par",
        "target_minus_venue_par",
        "first_innings_wickets",
        "runs_last_18",
        "wickets_last_18",
        "elo_diff",
        "toss_winner_is_batting",
        "toss_decision_bat",
        "is_powerplay",
        "is_death",
        "phase",
        "batting_team_won",
        "eligible_for_model",
        "winner",
        "bat_first",
        "split",
        "p_heuristic",
        "p_logistic",
        "p_lightgbm_raw",
        "win_prob_batting",
        "win_prob_bat_first",
        "scheduled_balls",
        "elo_bat",
        "elo_bowl",
    ]
    balls = features.loc[:, keep].copy()
    # Full table stays local for evaluation. The dashboard artefact is written
    # later, after metrics are computed, with only the columns the app reads.
    balls.to_parquet(ARTIFACTS_DIR / "balls_full.parquet", index=False, compression="zstd")
    joblib.dump(model.to_bundle(), ARTIFACTS_DIR / "model.joblib")

    context = attach_pre_match_context(matches)
    context.to_parquet(ARTIFACTS_DIR / "matches_context.parquet", index=False)
    latest_elo_table(matches).to_parquet(ARTIFACTS_DIR / "elo.parquet", index=False)
    latest_venue_pars(matches).to_parquet(ARTIFACTS_DIR / "venue_pars.parquet", index=False)
    return model


def run_evaluate() -> dict[str, Any]:
    balls = pd.read_parquet(ARTIFACTS_DIR / "balls_full.parquet")
    matches = pd.read_parquet(ARTIFACTS_DIR / "matches.parquet")
    bundle = joblib.load(ARTIFACTS_DIR / "model.joblib")
    model = WinProbabilityModel(innings1=bundle["innings1"], innings2=bundle["innings2"])

    # Score real deliveries on the held-out seasons. Start-of-innings rows are
    # chart anchors, not model evaluation points.
    test = balls.loc[
        (balls["split"] == "test")
        & balls["eligible_for_model"]
        & (balls["delivery_index"] > 0)
    ].copy()
    from ipl_wp.evaluate import forward_calibration_study

    study = forward_calibration_study(balls)
    _write_json(ARTIFACTS_DIR / "calibration_study.json", study)

    report = evaluate_frame(
        test,
        {
            "heuristic": "p_heuristic",
            "logistic": "p_logistic",
            "lightgbm_raw": "p_lightgbm_raw",
            "lightgbm_calibrated": "win_prob_batting",
        },
    )
    table = comparison_table(report)
    table.to_csv(ARTIFACTS_DIR / "metrics_comparison.csv", index=False)
    _write_json(ARTIFACTS_DIR / "metrics.json", report)

    # Turning points and WPA use every scored regulation match so the explorer
    # can open historical games, including those outside the test seasons.
    scored = balls.loc[balls["eligible_for_model"]].copy()
    turning = all_turning_points(scored, top_n=5)
    turning.to_parquet(ARTIFACTS_DIR / "turning_points.parquet", index=False)

    played = delivery_wpa(scored)
    # Store every player; the dashboard applies the minimum-balls filter.
    batters = batter_leaderboard(played, min_balls=1)
    bowlers = bowler_leaderboard(played, min_balls=1)
    batters.to_parquet(ARTIFACTS_DIR / "wpa_batters.parquet", index=False)
    bowlers.to_parquet(ARTIFACTS_DIR / "wpa_bowlers.parquet", index=False)
    season_leaderboards(played, min_balls=1).to_parquet(
        ARTIFACTS_DIR / "wpa_seasons.parquet", index=False
    )
    played.loc[
        :,
        [
            "match_id",
            "season",
            "innings",
            "delivery_index",
            "batter",
            "bowler",
            "wpa_batter",
            "wpa_bowler",
        ],
    ].to_parquet(ARTIFACTS_DIR / "wpa_deliveries.parquet", index=False)

    importance = global_importance(model, test)
    importance.to_parquet(ARTIFACTS_DIR / "shap_importance.parquet", index=False)

    summary = json.loads((ARTIFACTS_DIR / "data_summary.json").read_text(encoding="utf-8"))
    summary["test_balls"] = int(len(test))
    summary["test_matches"] = int(test["match_id"].nunique())
    summary["train_matches"] = int(
        balls.loc[(balls["split"] == "train") & balls["eligible_for_model"], "match_id"].nunique()
    )
    summary["val_matches"] = int(
        balls.loc[(balls["split"] == "val") & balls["eligible_for_model"], "match_id"].nunique()
    )
    _write_json(ARTIFACTS_DIR / "data_summary.json", summary)

    # Keep a small human-readable snapshot for the README authoring step.
    snapshot = {
        "data": summary,
        "comparison": table.to_dict(orient="records"),
        "n_matches_parsed": int(len(matches)),
    }
    _write_json(ARTIFACTS_DIR / "run_snapshot.json", snapshot)
    write_app_balls(balls)
    return snapshot


APP_BALL_COLUMNS = [
    "match_id",
    "season",
    "innings",
    "delivery_index",
    "ball_label",
    "batting_team",
    "bowling_team",
    "batter",
    "bowler",
    "runs_total",
    "is_legal",
    "is_wicket",
    "is_four",
    "is_six",
    "player_out",
    "wicket_kind",
    "runs",
    "wickets_lost",
    "wickets_in_hand",
    "legal_balls_bowled",
    "balls_remaining",
    "current_run_rate",
    "target",
    "runs_needed",
    "required_run_rate",
    "rrr_minus_crr",
    "venue_par",
    "projected_minus_par",
    "run_rate_ratio",
    "score_vs_par",
    "target_to_par",
    "target_minus_venue_par",
    "first_innings_wickets",
    "runs_last_18",
    "wickets_last_18",
    "elo_diff",
    "toss_winner_is_batting",
    "toss_decision_bat",
    "is_powerplay",
    "is_death",
    "phase",
    "eligible_for_model",
    "win_prob_batting",
    "win_prob_bat_first",
]


def write_app_balls(balls: pd.DataFrame) -> None:
    """Write the compact ball table the dashboard loads."""
    lean = balls.loc[:, APP_BALL_COLUMNS].copy()
    for column in lean.select_dtypes(include=["float64", "float32"]).columns:
        lean[column] = lean[column].astype("float32")
    for column in lean.select_dtypes(include=["int64", "int32"]).columns:
        lean[column] = pd.to_numeric(lean[column], downcast="integer")
    for column in (
        "match_id",
        "ball_label",
        "batting_team",
        "bowling_team",
        "batter",
        "bowler",
        "player_out",
        "wicket_kind",
        "phase",
    ):
        lean[column] = lean[column].astype("category")
    lean.to_parquet(ARTIFACTS_DIR / "balls.parquet", index=False, compression="zstd")
