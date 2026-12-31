"""Match Explorer: win-probability worm, turning points, and ball replay."""

from __future__ import annotations

import time

import streamlit as st

from ipl_wp.explain import explain_row, label_feature
from ipl_wp.format import count_noun
from ipl_wp.teams import team_short
from ui import (
    apply_page,
    artifacts_ready,
    fmt_num,
    fmt_pct,
    footer,
    load_balls,
    load_matches,
    load_model,
    load_turning_points,
    match_label,
    metric_card,
    missing_artifacts,
    worm_figure,
)

apply_page("Match Explorer")
st.title("Match Explorer")
st.markdown(
    '<div class="subtle">Ball-by-ball win probability for a completed IPL match. '
    "The worm uses only information that was available at each delivery.</div>",
    unsafe_allow_html=True,
)

if not artifacts_ready():
    missing_artifacts()
    footer()
    st.stop()

matches = load_matches()
balls = load_balls()
turning = load_turning_points()

seasons = sorted(matches["season"].unique(), reverse=True)
left, right = st.columns([1, 2.2])
with left:
    season = st.selectbox("Season", seasons, index=0)
with right:
    season_matches = matches.loc[matches["season"] == season].copy()
    season_matches["label"] = season_matches.apply(match_label, axis=1)
    labels = season_matches["label"].tolist()
    default = 0
    # The 2019 final is a useful default: Mumbai Indians beat Chennai Super Kings by one run.
    if season == 2019:
        final_rows = season_matches.loc[season_matches["match_id"].astype(str) == "1181768", "label"]
        if not final_rows.empty and final_rows.iloc[0] in labels:
            default = labels.index(final_rows.iloc[0])
    choice = st.selectbox("Match", labels, index=default)

selected = season_matches.loc[season_matches["label"] == choice].iloc[0]
match_balls = balls.loc[balls["match_id"] == str(selected.match_id)].sort_values(
    ["innings", "delivery_index"]
)

if match_balls.empty:
    st.warning("No ball-by-ball rows were stored for this match.")
    footer()
    st.stop()

winner = selected.winner if selected.winner else "No result"
result_bits = []
if selected.win_by_runs:
    result_bits.append(f"won by {count_noun(int(selected.win_by_runs), 'run')}")
elif selected.win_by_wickets:
    result_bits.append(f"won by {count_noun(int(selected.win_by_wickets), 'wicket')}")
elif selected.is_tie:
    result_bits.append("tied, decided by a super over")
elif selected.is_no_result:
    result_bits.append("no result")

c1, c2, c3, c4 = st.columns(4)
with c1:
    metric_card("Result", winner, "Match winner after any super over.")
with c2:
    metric_card(
        "First innings",
        f"{int(selected.first_innings_runs)} · target {int(selected.target_runs) or '—'}",
        "First-innings total and the chase target.",
    )
with c3:
    metric_card(
        "Venue",
        str(selected.city) if selected.city else selected.venue.split(",")[-1].strip(),
        selected.venue,
    )
with c4:
    metric_card(
        "Toss",
        f"{team_short(selected.toss_winner)} · {selected.toss_decision}",
        "Toss winner and decision.",
    )

st.caption(
    f"{selected.team1} vs {selected.team2} · {selected.date} · {selected.venue}. "
    + (" ".join(result_bits) if result_bits else "")
)
if not bool(selected.eligible_for_model):
    st.warning(
        f"This match is excluded from model training and evaluation "
        f"({selected.exclusion_reason.replace('_', ' ')}). "
        "The chart is shown only when regulation win probabilities were scored."
    )

if match_balls["win_prob_batting"].isna().all() or not bool(selected.eligible_for_model):
    st.info("Win probabilities are produced for completed, non-reduced matches with a regulation result.")
    footer()
    st.stop()

n = len(match_balls)
match_token = str(selected.match_id)
if st.session_state.get("replay_match") != match_token:
    st.session_state.replay_match = match_token
    st.session_state.replay_i = n - 1
    st.session_state.replay_slider = n - 1
    st.session_state.playing = False
if "playing" not in st.session_state:
    st.session_state.playing = False

ctrl1, ctrl2, ctrl3 = st.columns([1, 1, 4])
with ctrl1:
    if st.button("Play" if not st.session_state.playing else "Pause"):
        st.session_state.playing = not st.session_state.playing
        if st.session_state.playing and st.session_state.replay_i >= n - 1:
            st.session_state.replay_i = 0
            st.session_state.replay_slider = 0
with ctrl2:
    if st.button("Reset"):
        st.session_state.playing = False
        st.session_state.replay_i = n - 1
        st.session_state.replay_slider = n - 1

replay_i = st.slider("Replay ball", 0, n - 1, key="replay_slider")
st.session_state.replay_i = replay_i
current = match_balls.iloc[replay_i]

match_turning = turning.loc[turning["match_id"].astype(str) == str(selected.match_id)].copy()
if not match_turning.empty:
    match_turning = match_turning.sort_values("abs_swing", ascending=False)

st.plotly_chart(
    worm_figure(
        match_balls,
        str(selected.bat_first),
        str(selected.chase_team),
        upto_index=replay_i,
        turning=match_turning,
    )
)

p_first = float(current.win_prob_bat_first)
s1, s2, s3 = st.columns(3)
with s1:
    metric_card(
        str(selected.bat_first),
        fmt_pct(p_first),
        "Win probability for the side that batted first, after this ball.",
    )
with s2:
    metric_card(
        str(selected.chase_team) if selected.chase_team else "Chase",
        fmt_pct(1.0 - p_first),
        "Win probability for the chasing side, after this ball.",
    )
with s3:
    metric_card(
        "State",
        f"{int(current.runs)}/{int(current.wickets_lost)} · {current.ball_label}",
        "Score and ball label after the selected delivery. Innings 1 is the first half of the worm.",
    )

st.subheader("Turning points")
if match_turning.empty:
    st.write("No turning points were stored for this match.")
else:
    for row in match_turning.itertuples():
        st.write(f"- {row.description}")

st.subheader("Why this ball moved the number")
if int(current.delivery_index) == 0:
    st.write("This is the start of the innings, before a ball has been bowled.")
else:
    model = load_model()
    explanation = explain_row(model, current, top_n=5)
    for row in explanation.itertuples():
        direction = "raises" if row.contribution > 0 else "lowers"
        st.write(
            f"- {label_feature(row.feature)} = {fmt_num(float(row.value), 2)} "
            f"{direction} the batting side's chances "
            f"(contribution {row.contribution:+.3f} in log-odds)."
        )
    st.caption(
        "Contributions are TreeSHAP values from the innings model. "
        "They explain the probability after the ball, not a causal effect of the player."
    )

if st.session_state.playing:
    if st.session_state.replay_i < n - 1:
        time.sleep(0.12)
        st.session_state.replay_i += 1
        st.session_state.replay_slider = st.session_state.replay_i
        st.rerun()
    else:
        st.session_state.playing = False

footer()
