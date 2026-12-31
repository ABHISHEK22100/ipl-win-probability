"""What-if chase simulator."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.append(str(Path(__file__).resolve().parents[1]))

from ipl_wp.explain import explain_row, label_feature
from ipl_wp.scenario import chase_scenario
from ipl_wp.teams import canonical_team
from ui import (
    apply_page,
    artifacts_ready,
    fmt_num,
    fmt_pct,
    footer,
    load_model,
    load_table,
    metric_card,
    missing_artifacts,
)

apply_page("What-If Simulator")
st.title("What-If Simulator")
st.markdown(
    '<div class="subtle">Enter a chase. The model returns the batting side\'s '
    "win probability and the features that pushed it up or down.</div>",
    unsafe_allow_html=True,
)

if not artifacts_ready():
    missing_artifacts()
    footer()
    st.stop()

elo = load_table("elo.parquet")
venues = load_table("venue_pars.parquet")
if elo.empty or venues.empty:
    st.info("Team ratings or venue pars are missing. Run `make train` and `make evaluate`.")
    footer()
    st.stop()

teams = sorted(elo["team"].tolist())
venue_names = sorted(venues["venue"].tolist())

c1, c2 = st.columns(2)
with c1:
    batting = st.selectbox(
        "Chasing side",
        teams,
        index=teams.index("Chennai Super Kings") if "Chennai Super Kings" in teams else 0,
    )
    defenders = [t for t in teams if t != batting]
    bowling_default = defenders.index("Mumbai Indians") if "Mumbai Indians" in defenders else 0
    bowling = st.selectbox("Defending side", defenders, index=bowling_default)
    venue_default = (
        venue_names.index("Wankhede Stadium, Mumbai")
        if "Wankhede Stadium, Mumbai" in venue_names
        else 0
    )
    venue = st.selectbox("Venue", venue_names, index=venue_default)
with c2:
    target = st.number_input("Target", min_value=1, max_value=320, value=180, step=1)
    runs_needed = st.number_input("Runs needed", min_value=0, max_value=320, value=54, step=1)
    balls_remaining = st.number_input("Balls remaining", min_value=0, max_value=120, value=36, step=1)
    wickets_in_hand = st.slider("Wickets in hand", 0, 10, 6)

if runs_needed > target:
    st.warning("Runs needed cannot exceed the target. Lower the runs needed or raise the target.")
    footer()
    st.stop()

elo_map = dict(zip(elo["team"], elo["elo"], strict=False))
venue_par = float(venues.loc[venues["venue"] == venue, "venue_par"].iloc[0])
elo_diff = float(elo_map.get(canonical_team(batting), 1500) - elo_map.get(canonical_team(bowling), 1500))

scenario = chase_scenario(
    runs_needed=int(runs_needed),
    balls_remaining=int(balls_remaining),
    wickets_in_hand=int(wickets_in_hand),
    target=int(target),
    venue_par=venue_par,
    elo_diff=elo_diff,
)
model = load_model()
probability = float(model.predict(scenario)[0])

m1, m2, m3 = st.columns(3)
with m1:
    metric_card("Chase win probability", fmt_pct(probability), "Probability that the chasing side wins, from the LightGBM model.")
with m2:
    rr = float(scenario.loc[0, "required_run_rate"])
    metric_card("Required rate", fmt_num(rr, 2), "Runs needed per over from this point.")
with m3:
    metric_card("Venue par", fmt_num(venue_par, 1), "Shrunk mean first-innings score at this ground over recent seasons.")

st.subheader("Why the model landed here")
explanation = explain_row(model, scenario.iloc[0], top_n=5)
for row in explanation.itertuples():
    direction = "raises" if row.contribution > 0 else "lowers"
    st.write(
        f"- {label_feature(row.feature)} = {fmt_num(float(row.value), 2)} "
        f"{direction} the chase probability (contribution {row.contribution:+.3f})."
    )

st.caption(
    "Recent momentum is set to a neutral three-over window unless you change the inputs above. "
    "Elo and venue par are the closing values after the latest season in the dataset. "
    "This is a scenario tool, not a betting price."
)
footer()
