"""Win Probability Added leaderboards."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.append(str(Path(__file__).resolve().parents[1]))

from ui import apply_page, artifacts_ready, fmt_num, footer, load_table, missing_artifacts

apply_page("Player Impact")
st.title("Player Impact")
st.markdown(
    '<div class="subtle">Win Probability Added credits each delivery to the batter '
    "and the bowler. A minimum-balls filter keeps short samples off the board.</div>",
    unsafe_allow_html=True,
)

if not artifacts_ready():
    missing_artifacts()
    footer()
    st.stop()

batters = load_table("wpa_batters.parquet")
bowlers = load_table("wpa_bowlers.parquet")
seasons = load_table("wpa_seasons.parquet")

st.write(
    "On each ball, WPA is the change in the batting side's win probability. "
    "The batter receives that change. The bowler receives the opposite change. "
    "A six in a tight chase therefore counts for more than a six when the match is already decided."
)
st.caption(
    "Caveats: WPA depends on the match situation, inherits any bias in the probability model, "
    "and is not a pure measure of skill. Run-outs and extras still move the probability; "
    "credit follows the batter and bowler named on the delivery."
)

scope = st.radio("Scope", ["All-time", "Season"], horizontal=True)
role = st.radio("Role", ["Batters", "Bowlers"], horizontal=True)
min_balls = st.slider(
    "Minimum balls",
    min_value=60,
    max_value=600,
    value=300 if scope == "All-time" else 120,
    step=20,
    help="Batters are counted on every delivery they faced. Bowlers are counted on legal deliveries.",
)

if scope == "All-time":
    table = batters if role == "Batters" else bowlers
    if table.empty:
        st.info("Leaderboards have not been built yet. Run `make evaluate`.")
        footer()
        st.stop()
    shown = table.loc[table["balls"] >= min_balls].copy()
else:
    if seasons.empty:
        st.info("Season leaderboards have not been built yet. Run `make evaluate`.")
        footer()
        st.stop()
    season_values = sorted(seasons["season"].unique(), reverse=True)
    season = st.selectbox("Season", season_values)
    role_key = "batter" if role == "Batters" else "bowler"
    shown = seasons.loc[
        (seasons["season"] == season) & (seasons["role"] == role_key) & (seasons["balls"] >= min_balls)
    ].copy()

if shown.empty:
    st.info("No players meet this minimum-balls filter.")
    footer()
    st.stop()

shown = shown.sort_values("wpa", ascending=False).reset_index(drop=True)
shown["rank"] = shown.index + 1
display = shown.loc[:, ["rank", "player", "wpa", "balls", "matches", "wpa_per_ball"]].copy()
display["wpa"] = display["wpa"].map(lambda v: fmt_num(float(v), 2))
display["wpa_per_ball"] = display["wpa_per_ball"].map(lambda v: fmt_num(float(v), 4))
st.dataframe(display, use_container_width=True, hide_index=True, height=420)
st.caption(f"{len(display)} players shown.")
footer()
