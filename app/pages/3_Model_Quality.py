"""Model quality: metrics, calibration, and feature importance."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parents[1]))

from ipl_wp.explain import label_feature
from ui import (
    apply_page,
    artifacts_ready,
    fmt_num,
    footer,
    load_json,
    load_table,
    missing_artifacts,
    reliability_figure,
)

apply_page("Model Quality")
st.title("Model Quality")
st.markdown(
    '<div class="subtle">Held-out seasons only. Every ball from a match stays in one split, '
    "and the split follows time: earlier seasons train, the next season validates, "
    "the latest seasons test.</div>",
    unsafe_allow_html=True,
)

if not artifacts_ready():
    missing_artifacts()
    footer()
    st.stop()

metrics = load_json("metrics.json")
summary = load_json("data_summary.json")
study = load_json("calibration_study.json")
importance = load_table("shap_importance.parquet")

if not metrics:
    st.info("Metrics are missing. Run `make evaluate`.")
    footer()
    st.stop()

if summary:
    st.caption(
        f"Test seasons 2024–{summary.get('season_max', '')} · "
        f"{summary.get('test_matches', '—')} matches · {summary.get('test_balls', '—')} balls."
    )

rows = []
labels = {
    "heuristic": "Required-rate heuristic",
    "logistic": "Logistic regression",
    "lightgbm_calibrated": "LightGBM",
}
for key, label in labels.items():
    block = metrics["models"].get(key)
    if not block:
        continue
    rows.append(
        {
            "Model": label,
            "Log loss": fmt_num(block["overall"]["log_loss"], 4),
            "Brier": fmt_num(block["overall"]["brier"], 4),
            "Log loss, innings 1": fmt_num(block["by_innings"]["1"]["log_loss"], 4),
            "Log loss, innings 2": fmt_num(block["by_innings"]["2"]["log_loss"], 4),
        }
    )
st.subheader("Comparison on the test seasons")
st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
st.caption(
    "Log loss and Brier score are lower when probabilities are better. "
    "The deployed model is LightGBM. A forward calibration check on seasons through 2023 "
    "did not support a post-hoc probability map, so the raw scores are used."
)

st.subheader("Reliability")
phase = st.selectbox("Slice", ["overall", "powerplay", "middle", "death", "innings 1", "innings 2"])
reliability = metrics["reliability"]["lightgbm_calibrated"]
if phase == "overall":
    points = reliability["overall"]
elif phase.startswith("innings"):
    points = reliability["by_innings"][phase[-1]]
else:
    points = reliability["by_phase"][phase]
st.caption(f"Reliability · {phase}")
st.plotly_chart(reliability_figure(points), use_container_width=True)

if study:
    st.subheader("Calibration check before the test seasons")
    st.write(
        "Each row fits a calibrator on the previous season and scores the next one. "
        "This check stops at 2023, so the test seasons are not used to choose the deployed probabilities."
    )
    fold = pd.DataFrame(study["folds"])
    fold["innings"] = fold["innings"].map(lambda v: f"Innings {int(v)}")
    for column in ("raw", "platt", "isotonic"):
        fold[column] = fold[column].map(lambda v: fmt_num(float(v), 4))
    fold = fold.rename(
        columns={
            "innings": "Innings",
            "season": "Scored season",
            "raw": "Raw",
            "platt": "Platt",
            "isotonic": "Isotonic",
        }
    )
    st.dataframe(fold, use_container_width=True, hide_index=True)
    means = study.get("mean_log_loss", {})
    if means:
        st.caption(
            "Mean forward log loss · "
            + " · ".join(f"{name} {fmt_num(value, 4)}" for name, value in means.items())
            + f" · selected: {study.get('selected', 'raw')}"
        )

st.subheader("Feature importance")
if importance.empty:
    st.info("Feature importance has not been written yet.")
else:
    innings = st.radio("Innings", [1, 2], horizontal=True, format_func=lambda v: f"Innings {v}")
    subset = importance.loc[importance["innings"] == innings].sort_values("mean_abs_shap")
    subset = subset.assign(label=subset["feature"].map(label_feature))
    fig = px.bar(
        subset,
        x="mean_abs_shap",
        y="label",
        orientation="h",
        labels={"mean_abs_shap": "Mean |SHAP|", "label": ""},
    )
    fig.update_layout(template="ipl", height=480, showlegend=False)
    fig.update_traces(marker_color="#3D5A80")
    st.plotly_chart(fig, use_container_width=True)
    st.caption(
        "Mean absolute TreeSHAP value on a sample of held-out test balls. "
        "Larger values moved the model's log-odds more, on average."
    )

footer()
