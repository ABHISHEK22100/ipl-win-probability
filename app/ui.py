"""Shared dashboard chrome, formatting, and cached artefact loading."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

from ipl_wp.config import ARTIFACTS_DIR
from ipl_wp.models import WinProbabilityModel
from ipl_wp.teams import team_color, team_short

PLOT_FONT = "IBM Plex Sans, Source Sans 3, sans-serif"
INK = "#1F2428"
MUTED = "#5E676E"
GRID = "#E4DFD6"
PAPER = "#F6F4F0"


def apply_page(title: str) -> None:
    st.set_page_config(
        page_title=f"{title} · IPL Win Probability",
        page_icon="◦",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Serif:wght@500;600&display=swap');
        html, body, [class*="css"] { font-family: "IBM Plex Sans", sans-serif; }
        #MainMenu, footer, header { visibility: hidden; }
        .block-container { padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1180px; }
        h1, h2, h3 { font-family: "IBM Plex Serif", serif; letter-spacing: -0.02em; color: #1F2428; }
        h1 { font-size: 2rem; font-weight: 600; margin-bottom: 0.2rem; }
        .subtle { color: #5E676E; font-size: 0.95rem; margin-bottom: 1.2rem; }
        .credit { color: #7A736A; font-size: 0.8rem; margin-top: 2.4rem; }
        .metric-card {
            background: #FFFCF8; border: 1px solid #E6E0D6; border-radius: 14px;
            padding: 0.9rem 1rem; min-height: 92px;
        }
        .metric-label { color: #6B645C; font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.04em; }
        .metric-value { color: #1F2428; font-size: 1.2rem; font-weight: 600; margin-top: 0.15rem; line-height: 1.25; overflow-wrap: anywhere; }
        div[data-testid="stSidebar"] { background: #EFEBE4; }
        </style>
        """,
        unsafe_allow_html=True,
    )
    pio.templates["ipl"] = go.layout.Template(
        layout=go.Layout(
            paper_bgcolor=PAPER,
            plot_bgcolor="#FFFCF8",
            font=dict(family=PLOT_FONT, color=INK, size=13),
            title=dict(font=dict(family="IBM Plex Serif, serif", size=18)),
            colorway=["#3D5A80", "#8E3B46", "#B0893E", "#3E7A78"],
            xaxis=dict(gridcolor=GRID, zeroline=False, linecolor=GRID),
            yaxis=dict(gridcolor=GRID, zeroline=False, linecolor=GRID),
            margin=dict(l=48, r=24, t=72, b=48),
            legend=dict(orientation="h", yanchor="bottom", y=1.12, x=0),
        )
    )
    pio.templates.default = "ipl"


def footer() -> None:
    st.markdown(
        '<div class="credit">Built by Abhishek Kumar · Data: Cricsheet, ODC Attribution License</div>',
        unsafe_allow_html=True,
    )


def fmt_pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def fmt_num(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}"


def metric_card(label: str, value: str, help_text: str) -> None:
    st.markdown(
        f'<div class="metric-card" title="{help_text}">'
        f'<div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div></div>',
        unsafe_allow_html=True,
    )


def artifacts_ready() -> bool:
    needed = ["balls.parquet", "matches.parquet", "model.joblib", "metrics.json"]
    return all((ARTIFACTS_DIR / name).exists() for name in needed)


def missing_artifacts() -> None:
    st.info(
        "Cached model artefacts are missing. From the repository root, run "
        "`make setup`, then `make data`, `make train`, and `make evaluate`."
    )


@st.cache_data(show_spinner="Loading match data…")
def load_matches() -> pd.DataFrame:
    frame = pd.read_parquet(ARTIFACTS_DIR / "matches.parquet")
    return frame.sort_values(["season", "date", "match_id"]).reset_index(drop=True)


@st.cache_data(show_spinner="Loading ball-by-ball predictions…")
def load_balls() -> pd.DataFrame:
    frame = pd.read_parquet(ARTIFACTS_DIR / "balls.parquet")
    for column in frame.select_dtypes(include=["category"]).columns:
        frame[column] = frame[column].astype(str)
    return frame


@st.cache_data(show_spinner=False)
def load_turning_points() -> pd.DataFrame:
    path = ARTIFACTS_DIR / "turning_points.parquet"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_parquet(path)


@st.cache_data(show_spinner=False)
def load_table(name: str) -> pd.DataFrame:
    path = ARTIFACTS_DIR / name
    if not path.exists():
        return pd.DataFrame()
    return pd.read_parquet(path)


@st.cache_data(show_spinner=False)
def load_json(name: str) -> dict:
    path = ARTIFACTS_DIR / name
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_resource(show_spinner="Loading model…")
def load_model() -> WinProbabilityModel:
    bundle = joblib.load(ARTIFACTS_DIR / "model.joblib")
    return WinProbabilityModel(innings1=bundle["innings1"], innings2=bundle["innings2"])


def match_label(row: pd.Series) -> str:
    stage = f" · {row.stage}" if isinstance(row.stage, str) and row.stage else ""
    return f"{row.date} · {team_short(row.team1)} vs {team_short(row.team2)}{stage}"


def team_line_color(team: str, opponent: str) -> str:
    color = team_color(team)
    if color == team_color(opponent):
        return "#3D5A80"
    return color


def worm_figure(
    balls: pd.DataFrame,
    bat_first: str,
    chase_team: str,
    upto_index: int | None = None,
    turning: pd.DataFrame | None = None,
) -> go.Figure:
    """Win-probability worm for both teams, with wickets and boundaries."""
    frame = balls.sort_values(["innings", "delivery_index"]).copy()
    frame["x"] = range(len(frame))
    if upto_index is not None:
        visible = frame.iloc[: upto_index + 1]
    else:
        visible = frame

    p_first = visible["win_prob_bat_first"].astype(float)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=visible["x"],
            y=p_first,
            name=bat_first,
            mode="lines",
            line=dict(color=team_line_color(bat_first, chase_team), width=2.4),
            hovertemplate="%{text}<br>" + bat_first + " %{y:.1%}<extra></extra>",
            text=[
                f"Inn {int(r.innings)} · {r.ball_label} · {int(r.runs)}/{int(r.wickets_lost)}"
                for r in visible.itertuples()
            ],
        )
    )
    fig.add_trace(
        go.Scatter(
            x=visible["x"],
            y=1.0 - p_first,
            name=chase_team,
            mode="lines",
            line=dict(color=team_line_color(chase_team, bat_first), width=2.4),
            hovertemplate="%{text}<br>" + chase_team + " %{y:.1%}<extra></extra>",
            text=[
                f"Inn {int(r.innings)} · {r.ball_label} · {int(r.runs)}/{int(r.wickets_lost)}"
                for r in visible.itertuples()
            ],
        )
    )

    wickets = visible.loc[visible["is_wicket"] & (visible["delivery_index"] > 0)]
    if not wickets.empty:
        fig.add_trace(
            go.Scatter(
                x=wickets["x"],
                y=wickets["win_prob_bat_first"],
                mode="markers",
                name="Wicket",
                marker=dict(symbol="x", size=8, color="#3A3330"),
                hovertemplate="Wicket · %{text}<extra></extra>",
                text=wickets["player_out"],
            )
        )
    boundaries = visible.loc[(visible["is_four"] | visible["is_six"]) & (visible["delivery_index"] > 0)]
    if not boundaries.empty:
        fig.add_trace(
            go.Scatter(
                x=boundaries["x"],
                y=boundaries["win_prob_bat_first"],
                mode="markers",
                name="Boundary",
                marker=dict(symbol="circle", size=6, color="#C4B8A5", line=dict(width=0)),
                hovertemplate="Boundary · %{text}<extra></extra>",
                text=boundaries["ball_label"],
            )
        )

    # Innings break.
    second = frame.loc[frame["innings"] == 2]
    if not second.empty:
        break_x = int(second["x"].iloc[0]) - 0.5
        fig.add_vline(x=break_x, line_width=1, line_dash="dot", line_color="#B7AFA4")

    if turning is not None and not turning.empty:
        annotated = 0
        used_x: list[int] = []
        # Prefer the largest swings, but skip a label that would sit on top of one already drawn.
        for row in turning.itertuples():
            hit = frame.loc[
                (frame["innings"] == row.innings) & (frame["delivery_index"] == row.delivery_index)
            ]
            if hit.empty:
                continue
            x = int(hit["x"].iloc[0])
            if upto_index is not None and x > upto_index:
                continue
            if any(abs(x - prev) < 18 for prev in used_x):
                continue
            y = float(hit["win_prob_bat_first"].iloc[0])
            # Keep labels inside the plotting area near the right edge.
            ax = -36 if x > len(frame) - 18 else 0
            fig.add_annotation(
                x=x,
                y=y,
                text=str(row.ball_label),
                showarrow=True,
                arrowhead=0,
                arrowcolor="#8A8178",
                ax=ax,
                ay=-32 if annotated % 2 == 0 else 32,
                font=dict(size=11, color="#3A3330"),
                bgcolor="rgba(255,252,248,0.9)",
            )
            used_x.append(x)
            annotated += 1
            if annotated >= 3:
                break

    fig.update_layout(
        template="ipl",
        height=460,
        yaxis=dict(range=[-0.02, 1.02], tickformat=".0%", title="Win probability"),
        xaxis=dict(title="Balls, both innings", showgrid=False),
        hovermode="x unified",
        legend=dict(orientation="h", y=1.08),
    )
    return fig


def reliability_figure(rows: list[dict]) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Perfect calibration",
            line=dict(color="#C4B8A5", dash="dash", width=1.5),
        )
    )
    if rows:
        table = pd.DataFrame(rows)
        fig.add_trace(
            go.Scatter(
                x=table["mean_predicted"],
                y=table["mean_observed"],
                mode="markers+lines",
                name="Model",
                marker=dict(size=9, color="#3D5A80"),
                line=dict(color="#3D5A80", width=2),
                text=table["count"],
                hovertemplate="Predicted %{x:.2f}<br>Observed %{y:.2f}<br>Balls %{text}<extra></extra>",
            )
        )
    fig.update_layout(
        template="ipl",
        height=400,
        margin=dict(l=48, r=24, t=28, b=72),
        legend=dict(orientation="h", yanchor="top", y=-0.22, x=0),
        xaxis=dict(range=[0, 1], title="Mean predicted probability"),
        yaxis=dict(range=[0, 1], title="Observed win rate"),
    )
    return fig


def repo_root() -> Path:
    return ARTIFACTS_DIR.parent
