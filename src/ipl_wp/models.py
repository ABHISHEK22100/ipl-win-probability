"""Baselines, LightGBM models, and probability calibration.

Two LightGBM models are trained, one per innings. The first innings has no
target: the useful signal is scoring rate, wickets, and a projected total.
The chase is a different problem, dominated by runs required and resources
left. Separate models keep each feature set honest and make the interview
explanation straightforward.

A forward calibration check on seasons before the test window decides whether
a post-hoc map is used. In this build the deployed scores are the raw LightGBM
probabilities.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ipl_wp.config import (
    INNINGS1_FEATURES,
    INNINGS1_MONOTONE,
    INNINGS2_FEATURES,
    INNINGS2_MONOTONE,
    RANDOM_SEED,
)


def sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-x))


def heuristic_innings1(frame: pd.DataFrame) -> np.ndarray:
    """First-innings baseline from score versus recent venue par.

    Coefficients are fixed. They were chosen as a simple rule, not by
    optimising the test seasons. Early in the innings the estimate shrinks
    toward an even contest because the eventual total is still uncertain.
    """
    # Coefficients were chosen by a small grid on the training seasons only.
    progress = np.clip(frame["legal_balls_bowled"].to_numpy(dtype=float) / 120.0, 0.0, 1.0)
    score_gap = frame["score_vs_par"].to_numpy(dtype=float) / 20.0
    wicket_term = 0.06 * (frame["wickets_in_hand"].to_numpy(dtype=float) - 7.0)
    elo_term = frame["elo_diff"].to_numpy(dtype=float) / 400.0
    z = (0.25 + 0.75 * progress) * (0.9 * score_gap + wicket_term) + 0.5 * elo_term
    probs = np.asarray(sigmoid(z), dtype=float)
    return np.clip(probs, 0.03, 0.97)


def heuristic_innings2(frame: pd.DataFrame) -> np.ndarray:
    """Chase baseline from required rate, wickets in hand, and balls left.

    The chasing side is favoured when the required rate is below a
    wicket-adjusted par rate. Terminal states are pinned to 0 or 1.
    """
    runs_needed = frame["runs_needed"].to_numpy(dtype=float)
    balls_remaining = frame["balls_remaining"].to_numpy(dtype=float)
    wickets = frame["wickets_in_hand"].to_numpy(dtype=float)
    rrr = np.minimum(frame["required_run_rate"].to_numpy(dtype=float), 36.0)

    # Coefficients come from a small grid on the training seasons only.
    # A T20 chase stays alive at required rates above the long-run average
    # when wickets remain in hand.
    achievable = 7.2 + 0.25 * wickets
    overs_left = np.maximum(balls_remaining / 6.0, 1.0 / 6.0)
    z = 0.22 * (achievable - rrr) * np.sqrt(overs_left)
    probs = np.asarray(sigmoid(z), dtype=float)
    probs = np.clip(probs, 0.02, 0.98)

    probs = np.where(runs_needed <= 0, 1.0, probs)
    probs = np.where((balls_remaining <= 0) & (runs_needed > 0), 0.0, probs)
    probs = np.where((wickets <= 0) & (runs_needed > 0), 0.0, probs)
    return np.clip(probs, 0.0, 1.0)


def heuristic_predict(frame: pd.DataFrame) -> np.ndarray:
    out = np.zeros(len(frame), dtype=float)
    first = frame["innings"].to_numpy() == 1
    second = ~first
    if first.any():
        out[first] = heuristic_innings1(frame.loc[first])
    if second.any():
        out[second] = heuristic_innings2(frame.loc[second])
    return out


def _feature_matrix(frame: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    return frame.loc[:, features].astype(float)


def _xy(frame: pd.DataFrame, features: list[str]) -> tuple[pd.DataFrame, np.ndarray]:
    x = _feature_matrix(frame, features)
    y = frame["batting_team_won"].to_numpy(dtype=int)
    return x, y


@dataclass
class InningsModel:
    """One innings: logistic baseline, LightGBM, and isotonic calibrator."""

    name: str
    features: list[str]
    logistic: Pipeline
    booster: lgb.LGBMClassifier
    calibrator: Any
    calibration_method: str

    def predict_logistic(self, frame: pd.DataFrame) -> np.ndarray:
        x = _feature_matrix(frame, self.features)
        return self.logistic.predict_proba(x)[:, 1]

    def predict_raw(self, frame: pd.DataFrame) -> np.ndarray:
        x = _feature_matrix(frame, self.features)
        return self.booster.predict_proba(x)[:, 1]

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        raw = self.predict_raw(frame)
        calibrated = apply_calibrator(self.calibrator, raw)
        return np.clip(calibrated, 0.001, 0.999)

    def shap_contributions(self, frame: pd.DataFrame) -> np.ndarray:
        """TreeSHAP contributions from LightGBM, including the bias column."""
        x = _feature_matrix(frame, self.features)
        return np.asarray(self.booster.booster_.predict(x, pred_contrib=True))


def _fit_logistic(train: pd.DataFrame, features: list[str]) -> Pipeline:
    x, y = _xy(train, features)
    pipe = Pipeline(
        steps=[
            ("scale", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    max_iter=400,
                    solver="lbfgs",
                    random_state=RANDOM_SEED,
                ),
            ),
        ]
    )
    pipe.fit(x, y)
    return pipe


class PlattCalibrator:
    """Sigmoid calibration on the model's log-odds.

    Isotonic regression can follow a single validation season too closely.
    Platt scaling is the stabler alternative when the next seasons may differ.
    """

    def __init__(self) -> None:
        self.model = LogisticRegression(max_iter=200, solver="lbfgs")

    def fit(self, probabilities: np.ndarray, labels: np.ndarray) -> PlattCalibrator:
        logits = _logit(probabilities).reshape(-1, 1)
        self.model.fit(logits, labels)
        return self

    def predict(self, probabilities: np.ndarray) -> np.ndarray:
        logits = _logit(probabilities).reshape(-1, 1)
        return self.model.predict_proba(logits)[:, 1]


class IdentityCalibrator:
    def predict(self, probabilities: np.ndarray) -> np.ndarray:
        return np.asarray(probabilities, dtype=float)


def _logit(probabilities: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(probabilities, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(clipped / (1.0 - clipped))


def apply_calibrator(calibrator: Any, probabilities: np.ndarray) -> np.ndarray:
    return np.asarray(calibrator.predict(probabilities), dtype=float)


def _log_loss(labels: np.ndarray, probabilities: np.ndarray) -> float:
    from sklearn.metrics import log_loss

    clipped = np.clip(probabilities, 1e-6, 1 - 1e-6)
    return float(log_loss(labels, clipped, labels=[0, 1]))


def select_calibrator(
    raw_val: np.ndarray, y_val: np.ndarray
) -> tuple[Any, str]:
    """Pick identity, Platt, or isotonic using validation log loss only."""
    candidates: list[tuple[str, Any, np.ndarray]] = [
        ("identity", IdentityCalibrator(), raw_val),
    ]
    platt = PlattCalibrator().fit(raw_val, y_val)
    candidates.append(("platt", platt, platt.predict(raw_val)))
    isotonic = IsotonicRegression(out_of_bounds="clip", y_min=0.001, y_max=0.999)
    isotonic.fit(raw_val, y_val)
    candidates.append(("isotonic", isotonic, isotonic.predict(raw_val)))

    best_name = "identity"
    best_model: Any = candidates[0][1]
    best_loss = _log_loss(y_val, raw_val)
    for name, model, preds in candidates:
        loss = _log_loss(y_val, preds)
        if loss < best_loss - 1e-6:
            best_loss = loss
            best_name = name
            best_model = model
    return best_model, best_name


def _fit_lightgbm(
    train: pd.DataFrame,
    val: pd.DataFrame,
    features: list[str],
    monotone: dict[str, int],
) -> lgb.LGBMClassifier:
    x_train, y_train = _xy(train, features)
    x_val, y_val = _xy(val, features)
    constraints = [int(monotone.get(feature, 0)) for feature in features]
    model = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=500,
        learning_rate=0.035,
        num_leaves=31,
        max_depth=6,
        min_child_samples=90,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=1.5,
        monotone_constraints=constraints,
        random_state=RANDOM_SEED,
        n_jobs=2,
        verbosity=-1,
    )
    model.fit(
        x_train,
        y_train,
        eval_X=x_val,
        eval_y=y_val,
        eval_metric="binary_logloss",
        callbacks=[lgb.early_stopping(40, verbose=False), lgb.log_evaluation(period=0)],
    )
    return model


def fit_innings_model(
    name: str,
    features: list[str],
    train: pd.DataFrame,
    val: pd.DataFrame,
) -> InningsModel:
    """Fit one innings model.

    Post-hoc maps are not applied by default. A forward check on seasons
    before the test window is written by the evaluation step; a map is used
    only when that check shows it improves the following season.
    """
    logistic = _fit_logistic(train, features)
    monotone = INNINGS1_MONOTONE if name == "innings1" else INNINGS2_MONOTONE
    booster = _fit_lightgbm(train, val, features, monotone)
    return InningsModel(
        name=name,
        features=features,
        logistic=logistic,
        booster=booster,
        calibrator=IdentityCalibrator(),
        calibration_method="identity",
    )


@dataclass
class WinProbabilityModel:
    innings1: InningsModel
    innings2: InningsModel

    def _apply(self, frame: pd.DataFrame, method: str) -> np.ndarray:
        out = np.zeros(len(frame), dtype=float)
        for innings, model in ((1, self.innings1), (2, self.innings2)):
            mask = frame["innings"].to_numpy() == innings
            if not mask.any():
                continue
            subset = frame.loc[mask]
            if method == "logistic":
                preds = model.predict_logistic(subset)
            elif method == "raw":
                preds = model.predict_raw(subset)
            else:
                preds = model.predict(subset)
            out[mask] = preds
        return out

    def predict_logistic(self, frame: pd.DataFrame) -> np.ndarray:
        return self._apply(frame, "logistic")

    def predict_raw(self, frame: pd.DataFrame) -> np.ndarray:
        return self._apply(frame, "raw")

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return self._apply(frame, "calibrated")

    def to_bundle(self) -> dict[str, Any]:
        return {"innings1": self.innings1, "innings2": self.innings2}


def train_models(features: pd.DataFrame) -> WinProbabilityModel:
    """Fit both innings models on eligible regulation deliveries."""
    eligible = features.loc[features["eligible_for_model"] & (features["delivery_index"] >= 0)]
    train = eligible.loc[eligible["split"] == "train"]
    val = eligible.loc[eligible["split"] == "val"]
    if train.empty or val.empty:
        raise RuntimeError("Train or validation split is empty.")

    innings1 = fit_innings_model(
        "innings1",
        INNINGS1_FEATURES,
        train.loc[train["innings"] == 1],
        val.loc[val["innings"] == 1],
    )
    innings2 = fit_innings_model(
        "innings2",
        INNINGS2_FEATURES,
        train.loc[train["innings"] == 2],
        val.loc[val["innings"] == 2],
    )
    return WinProbabilityModel(innings1=innings1, innings2=innings2)
