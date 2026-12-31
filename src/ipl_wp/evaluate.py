"""Probabilistic evaluation: log loss, Brier score, and reliability curves."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss


def _safe_log_loss(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    clipped = np.clip(y_prob, 1e-6, 1 - 1e-6)
    return float(log_loss(y_true, clipped, labels=[0, 1]))


def score_predictions(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    return {
        "n": int(len(y_true)),
        "log_loss": _safe_log_loss(y_true, y_prob),
        "brier": float(brier_score_loss(y_true, y_prob)),
    }


def reliability_table(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10
) -> pd.DataFrame:
    """Equal-width reliability bins. Empty bins are omitted."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    indices = np.digitize(y_prob, bins[1:-1], right=True)
    rows: list[dict[str, float]] = []
    for b in range(n_bins):
        mask = indices == b
        if not mask.any():
            continue
        rows.append(
            {
                "bin": b,
                "bin_left": float(bins[b]),
                "bin_right": float(bins[b + 1]),
                "mean_predicted": float(y_prob[mask].mean()),
                "mean_observed": float(y_true[mask].mean()),
                "count": int(mask.sum()),
            }
        )
    return pd.DataFrame(rows)


def evaluate_frame(
    frame: pd.DataFrame,
    probability_columns: dict[str, str],
) -> dict[str, Any]:
    """Score each named probability column overall, by innings, and by phase."""
    y = frame["batting_team_won"].to_numpy(dtype=int)
    report: dict[str, Any] = {"models": {}, "reliability": {}}

    for model_name, column in probability_columns.items():
        model_report: dict[str, Any] = {
            "overall": score_predictions(y, frame[column].to_numpy()),
            "by_innings": {},
            "by_phase": {},
            "by_innings_phase": {},
        }
        for innings, subset in frame.groupby("innings"):
            model_report["by_innings"][str(int(innings))] = score_predictions(
                subset["batting_team_won"].to_numpy(), subset[column].to_numpy()
            )
        for phase, subset in frame.groupby("phase"):
            model_report["by_phase"][str(phase)] = score_predictions(
                subset["batting_team_won"].to_numpy(), subset[column].to_numpy()
            )
        for (innings, phase), subset in frame.groupby(["innings", "phase"]):
            key = f"innings{int(innings)}_{phase}"
            model_report["by_innings_phase"][key] = score_predictions(
                subset["batting_team_won"].to_numpy(), subset[column].to_numpy()
            )
        report["models"][model_name] = model_report
        report["reliability"][model_name] = {
            "overall": reliability_table(y, frame[column].to_numpy()).to_dict(orient="records"),
            "by_innings": {
                str(int(innings)): reliability_table(
                    subset["batting_team_won"].to_numpy(), subset[column].to_numpy()
                ).to_dict(orient="records")
                for innings, subset in frame.groupby("innings")
            },
            "by_phase": {
                str(phase): reliability_table(
                    subset["batting_team_won"].to_numpy(), subset[column].to_numpy()
                ).to_dict(orient="records")
                for phase, subset in frame.groupby("phase")
            },
        }
    return report


def forward_calibration_study(features: pd.DataFrame) -> dict[str, Any]:
    """Check whether a calibrator fit on season S-1 helps season S.

    Only seasons up to the validation year are used. The test seasons stay
    untouched, so this study can decide whether to deploy a post-hoc map.
    """
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression

    from ipl_wp.config import (
        INNINGS1_FEATURES,
        INNINGS1_MONOTONE,
        INNINGS2_FEATURES,
        INNINGS2_MONOTONE,
    )
    from ipl_wp.models import _fit_lightgbm, _logit

    pool = features.loc[features["eligible_for_model"] & (features["delivery_index"] > 0)]
    study: dict[str, Any] = {"folds": [], "mean_log_loss": {}}
    method_scores: dict[str, list[float]] = {"raw": [], "platt": [], "isotonic": []}

    for innings, feat_names, monotone in (
        (1, INNINGS1_FEATURES, INNINGS1_MONOTONE),
        (2, INNINGS2_FEATURES, INNINGS2_MONOTONE),
    ):
        innings_pool = pool.loc[pool["innings"] == innings]
        for season in (2021, 2022, 2023):
            train = innings_pool.loc[innings_pool["season"] < season - 1]
            previous = innings_pool.loc[innings_pool["season"] == season - 1]
            current = innings_pool.loc[innings_pool["season"] == season]
            if train.empty or previous.empty or current.empty:
                continue
            booster = _fit_lightgbm(train, previous, feat_names, monotone)
            raw_prev = booster.predict_proba(previous.loc[:, feat_names].astype(float))[:, 1]
            raw_cur = booster.predict_proba(current.loc[:, feat_names].astype(float))[:, 1]
            y_prev = previous["batting_team_won"].to_numpy(dtype=int)
            y_cur = current["batting_team_won"].to_numpy(dtype=int)

            platt = LogisticRegression(max_iter=200, solver="lbfgs")
            platt.fit(_logit(raw_prev).reshape(-1, 1), y_prev)
            platt_cur = platt.predict_proba(_logit(raw_cur).reshape(-1, 1))[:, 1]

            isotonic = IsotonicRegression(out_of_bounds="clip", y_min=0.001, y_max=0.999)
            isotonic.fit(raw_prev, y_prev)
            iso_cur = isotonic.predict(raw_cur)

            fold = {
                "innings": innings,
                "season": season,
                "raw": _safe_log_loss(y_cur, raw_cur),
                "platt": _safe_log_loss(y_cur, platt_cur),
                "isotonic": _safe_log_loss(y_cur, iso_cur),
            }
            study["folds"].append(fold)
            for method in method_scores:
                method_scores[method].append(fold[method])

    study["mean_log_loss"] = {
        method: float(np.mean(values)) for method, values in method_scores.items() if values
    }
    means = study["mean_log_loss"]
    study["selected"] = min(means, key=means.get) if means else "raw"
    return study


def comparison_table(report: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for model_name, model_report in report["models"].items():
        overall = model_report["overall"]
        rows.append(
            {
                "model": model_name,
                "n": overall["n"],
                "log_loss": overall["log_loss"],
                "brier": overall["brier"],
                "log_loss_innings1": model_report["by_innings"].get("1", {}).get("log_loss"),
                "log_loss_innings2": model_report["by_innings"].get("2", {}).get("log_loss"),
                "brier_innings1": model_report["by_innings"].get("1", {}).get("brier"),
                "brier_innings2": model_report["by_innings"].get("2", {}).get("brier"),
            }
        )
    return pd.DataFrame(rows)
