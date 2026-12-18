"""
corner_app.py
=============
Cornerscope: Dash app for scouting an opposition's corners.

  * pick the opposition and whether you want their corners *defended* or *taken*
  * filter by delivery type, first-contact zone, corner side and defensive scheme
  * see team-level outcomes against the league, a first-contact map and a corner list
  * pick a corner to watch it play out frame by frame (10 Hz tracking, -1.5 s to +15 s)
    next to its Corner Defence Score (CDS) breakdown, its P(shot) chain and the player scores

Run:   python corner_app.py      then open http://127.0.0.1:8050
"""
from __future__ import annotations

import math
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Dash, Input, Output, State, ctx, dash_table, dcc, html, no_update

import corner_app_data as cad
from corner_pipeline import RCFG

# ----------------------------------------------------------------------------------------- palette
GREEN, LIME, DAZURE, AZURE, GREY = "#00a82f", "#32fe6b", "#064c62", "#7acbff", "#252525"
CARD, CARD2, LINE, TEXT, MUTED = "#1f1f1f", "#262626", "#333333", "#f2f2f2", "#a3a3a3"
PITCH, PITCH_LINE = "#0d3440", "rgba(255,255,255,0.55)"
BAD, WARN = "#ff6b5e", "#ffb547"
OUTCOME_STYLE = {  # colour + symbol, so outcome is never colour-only
    "No shot": dict(color="#9aa7ab", symbol="circle"),
    "Shot": dict(color=WARN, symbol="triangle-up"),
    "Goal": dict(color=BAD, symbol="star"),
}
FONT = dict(family="Inter, Segoe UI, system-ui, sans-serif", color=TEXT, size=12)
VIEW_D = 40.0          # metres from the goal line shown on the pitch views
HALF_W = 34.0

DATA = cad.load()
C = DATA.corners
LEAGUE = dict(
    shot_rate=C.shot.mean(), goal_rate=C.goal.mean(), xg=C.xg_seq.mean(),
    fc_def=(C.contact_side == "defence").sum() / C.contact_side.notna().sum(), cds=C.CDS_100.mean(),
)
DEFAULT_TEAM = C.defending_team.value_counts().index[0]


# ----------------------------------------------------------------------------------------- helpers
def fmt(v, spec=".2f", na="–"):
    try:
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return na
        s = format(v, spec)
        return s[1:] if s[:1] in "+-" and not s.strip("+-0.%") else s      # no "-0.00"
    except (TypeError, ValueError):
        return str(v)


def base_layout(**kw):
    lay = dict(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=FONT,
               margin=dict(l=10, r=10, t=10, b=10), hoverlabel=dict(bgcolor=GREY, bordercolor=LIME, font=FONT))
    lay.update(kw)
    return lay


def pitch_shapes(view_d=VIEW_D, zones=False):
    """Attacking third as the attackers see it: x = true lateral position (left corners on the left) and
    y = distance from the goal line (goal at the top)."""
    ln = dict(color=PITCH_LINE, width=1.5)
    s = [
        dict(type="rect", x0=-HALF_W, x1=HALF_W, y0=0, y1=view_d, line=dict(width=0), fillcolor=PITCH, layer="below"),
        dict(type="line", x0=-HALF_W, x1=HALF_W, y0=0, y1=0, line=ln),                         # goal line
        dict(type="line", x0=-HALF_W, x1=-HALF_W, y0=0, y1=view_d, line=ln),                   # touchlines
        dict(type="line", x0=HALF_W, x1=HALF_W, y0=0, y1=view_d, line=ln),
        dict(type="rect", x0=-RCFG.box_half_width, x1=RCFG.box_half_width, y0=0, y1=RCFG.box_depth, line=ln),
        dict(type="rect", x0=-RCFG.six_yard_half_width, x1=RCFG.six_yard_half_width, y0=0, y1=RCFG.six_yard_depth, line=ln),
        dict(type="rect", x0=-RCFG.goal_half_width, x1=RCFG.goal_half_width, y0=-2.0, y1=0,
             line=dict(color="#ffffff", width=2), fillcolor="rgba(255,255,255,0.12)"),
        dict(type="circle", x0=-0.25, x1=0.25, y0=10.75, y1=11.25, fillcolor=PITCH_LINE, line=dict(width=0)),
    ]
    # penalty arc (radius 9.15 around the spot, outside the box)
    th = np.linspace(0, 2 * np.pi, 200)
    ax, ay = 9.15 * np.sin(th), 11 + 9.15 * np.cos(th)
    keep = ay > RCFG.box_depth
    pts = sorted(zip(ax[keep], ay[keep]))
    s.append(dict(type="path", path="M " + " L ".join(f"{x:.2f},{y:.2f}" for x, y in pts), line=ln))
    # corner arcs
    for sx in (-1, 1):
        a = np.linspace(0, np.pi / 2, 20)
        xs, ys = sx * (HALF_W - np.cos(a)), np.sin(a)
        s.append(dict(type="path", path="M " + " L ".join(f"{x:.2f},{y:.2f}" for x, y in zip(xs, ys)), line=ln))
    if view_d > 52:
        s.append(dict(type="line", x0=-HALF_W, x1=HALF_W, y0=52.5, y1=52.5, line=ln))
    if zones:  # first-contact zone boundaries (corner_pipeline.zone_of)
        dz = dict(color="rgba(122,203,255,0.45)", width=1, dash="dot")
        g, p, sy = RCFG.goal_half_width, RCFG.post_zone_depth, RCFG.six_yard_half_width
        for sx in (-1, 1):
            s.append(dict(type="line", x0=sx * g, x1=sx * g, y0=0, y1=p, line=dz))
            s.append(dict(type="line", x0=sx * sy, x1=sx * sy, y0=p, y1=RCFG.box_depth, line=dz))
        s.append(dict(type="line", x0=-RCFG.box_half_width, x1=-g, y0=p, y1=p, line=dz))
        s.append(dict(type="line", x0=g, x1=RCFG.box_half_width, y0=p, y1=p, line=dz))
    return s


def zone_text(sides):
    """Zone labels (x, depth, text) for the contact map. Near/far only has one meaning when every corner shown
    comes from the same flag, so a mix of sides is labelled left/right instead."""
    if set(sides) == {"Left"}:
        left, right = "near", "far"
    elif set(sides) == {"Right"}:
        left, right = "far", "near"
    else:
        left, right = "left", "right"
    return [(-12.0, 4.5, f"{left.capitalize()} post"), (12.0, 4.5, f"{right.capitalize()} post"),
            (-14.7, 13.0, f"Edge {left}"), (14.7, 13.0, f"Edge {right}"),
            (0, 2.7, "6-yd central"), (0, 13.5, "Pen. spot"), (0, 25, "Outside box")]


def reticle(x, y, r=1.5, arm=1.3):
    """Minimal scope reticle (ring + four ticks) as layout shapes, centred on a pitch position."""
    ln = dict(color=LIME, width=2)
    s = [dict(type="circle", x0=x - r, x1=x + r, y0=y - r, y1=y + r, line=ln)]
    for ux, uy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        s.append(dict(type="line", x0=x + ux * r * .6, y0=y + uy * r * .6,
                      x1=x + ux * (r + arm), y1=y + uy * (r + arm), line=ln))
    return s


def pitch_axes(fig, view_d=VIEW_D):
    fig.update_xaxes(range=[-HALF_W - 1, HALF_W + 1], visible=False, fixedrange=True)
    fig.update_yaxes(range=[view_d + 0.5, -3.2], visible=False, fixedrange=True, scaleanchor="x", scaleratio=1)


# ----------------------------------------------------------------------------------------- filtering
def filter_corners(team, role, deliveries, zones, sides, schemes):
    col = "defending_team" if role == "defending" else "attacking_team"
    f = C[C[col] == team]
    if deliveries:
        f = f[f.delivery_type.isin(deliveries)]
    if zones:
        f = f[f.zone.isin(zones)]
    if sides:
        f = f[f.side.isin(sides)]
    if schemes:
        f = f[f.def_scheme.isin(schemes)]
    return f


# ----------------------------------------------------------------------------------------- KPI tiles
def kpi(label, value, foot=None):
    return html.Div(className="kpi", children=[
        html.Div(label, className="k-label"), html.Div(value, className="k-value"),
        html.Div(foot or "", className="k-foot")])


def vs_league(val, league, higher_is_good, spec=".0%"):
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return html.Span(f"League {format(league, spec)}")
    if format(val, spec) == format(league, spec):
        return html.Span(f"League {format(league, spec)} · level")
    good = (val >= league) if higher_is_good else (val <= league)
    return html.Span([f"League {format(league, spec)} · ",
                      html.Span("better" if good else "worse", className="better" if good else "worse")])


def build_kpis(f, role):
    n = len(f)
    if n == 0:
        return [kpi("Corners", "0", "No corners match these filters")]
    fc_known = f.contact_side.notna().sum()
    defending = role == "defending"
    side = "defence" if defending else "attack"
    fc_rate = (f.contact_side == side).sum() / fc_known if fc_known else float("nan")
    league_fc = LEAGUE["fc_def"] if defending else 1 - LEAGUE["fc_def"]
    shot_rate, goals, xg = f.shot.mean(), int(f.goal.sum()), f.xg_seq.mean()
    return [
        kpi("Corners " + ("defended" if defending else "taken"), f"{n}",
            f"{f.match_id.nunique()} matches · small sample" if n < 15 else f"{f.match_id.nunique()} matches"),
        kpi("Shots " + ("conceded" if defending else "created"), f"{int(f.shot.sum())}  ({shot_rate:.0%})",
            vs_league(shot_rate, LEAGUE["shot_rate"], higher_is_good=not defending)),
        kpi("Goals " + ("conceded" if defending else "scored"), f"{goals}",
            vs_league(goals / n, LEAGUE["goal_rate"], higher_is_good=not defending, spec=".1%")),
        kpi("xG per corner", f"{xg:.3f}", vs_league(xg, LEAGUE["xg"], higher_is_good=not defending, spec=".3f")),
        kpi("First contact won", fmt(fc_rate, ".0%"),
            vs_league(fc_rate, league_fc, higher_is_good=True) if fc_known else "no contact data"),
        kpi("Avg CDS (0–100)" if defending else "Opp. defence CDS", f"{f.CDS_100.mean():.0f}",
            vs_league(f.CDS_100.mean(), LEAGUE["cds"], higher_is_good=defending, spec=".0f")),
    ]


# ----------------------------------------------------------------------------------------- contact map
def contact_map(f, selected):
    fig = go.Figure()
    for name, st in OUTCOME_STYLE.items():
        g = f[f.outcome == name]
        fig.add_trace(go.Scatter(
            x=g.contact_x, y=g.contact_d, mode="markers", name=name, customdata=g.key,
            marker=dict(size=13 if name != "Goal" else 17, color=st["color"], symbol=st["symbol"],
                        line=dict(color=PITCH, width=2)),
            text=[f"{r.fixture}<br>{r.minute}' · {r.attacking_team} corner ({r.side.lower()})<br>"
                  f"First contact: {r.contact_player if isinstance(r.contact_player, str) else '–'} "
                  f"({r.first_contact.lower()})<br>{r.zone_label} · {r.outcome} · xG {r.xg_seq:.2f}<br>"
                  f"CDS {r.CDS_100:.0f}/100" for r in g.itertuples()],
            hovertemplate="%{text}<extra></extra>"))
    sel = f[f.key == selected]
    shapes = pitch_shapes(zones=True)
    if len(sel) and pd.notna(sel.contact_x.iloc[0]):
        shapes += reticle(float(sel.contact_x.iloc[0]), float(sel.contact_d.iloc[0]))
    for x, y, t in zone_text(f.side):
        fig.add_annotation(x=x, y=y, text=t, showarrow=False, font=dict(size=9.5, color="rgba(122,203,255,0.8)"))
    for side, x, anchor in (("Left", -HALF_W + 1, "left"), ("Right", HALF_W - 1, "right")):
        fig.add_annotation(x=x, y=-1.6, text=f"{side} corners: {(f.side == side).sum()}", showarrow=False,
                           xanchor=anchor, font=dict(size=11, color=TEXT))
    fig.update_layout(**base_layout(shapes=shapes, height=420, clickmode="event",
                                    legend=dict(orientation="h", x=0, y=-0.02, yanchor="top", font=dict(size=12))))
    pitch_axes(fig)
    return fig


# ----------------------------------------------------------------------------------------- component profile
COMP_LABELS = {"O": "Organisation", "C": "Contest", "D": "Danger suppression", "R": "Recovery"}


def profile_fig(f, role="defending"):
    comps = list(COMP_LABELS)
    vals = [f[k].mean() for k in comps]
    fig = go.Figure(go.Bar(
        y=[COMP_LABELS[k] for k in comps], x=vals, orientation="h",
        marker=dict(color=[GREEN if (v or 0) >= 0 else BAD for v in vals], cornerradius=4),
        text=[fmt(v, "+.2f") for v in vals], textposition="outside", textfont=dict(color=TEXT),
        hovertemplate="%{y}: %{x:+.2f} SD vs league<extra></extra>", cliponaxis=False))
    lim = max(0.6, np.nanmax(np.abs(vals)) * 1.35) if len(f) else 1
    fig.add_vline(x=0, line=dict(color=MUTED, width=1))
    fig.update_layout(**base_layout(height=190, margin=dict(l=10, r=30, t=6, b=24), bargap=0.45))
    fig.update_xaxes(range=[-lim, lim], gridcolor="rgba(255,255,255,0.06)", zeroline=False,
                     title=dict(text="SD vs league average (0)  ·  right = better defending" + ("" if role == "defending" else " by their opponents"), font=dict(size=11, color=MUTED)))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return fig


# ----------------------------------------------------------------------------------------- animation
def _phase(t, t_contact, t_end):
    if t < 0:
        return "SET-UP"
    if t_contact is not None and t < t_contact:
        return "DELIVERY"
    if t_contact is not None and t < t_contact + 1.0:
        return "FIRST CONTACT"
    if t_end is not None and t >= t_end:
        return "SEQUENCE ENDED"
    return "SECOND PHASE"


def corner_animation(row, opp_team_id):
    w = cad.window_for(DATA, row.key)
    roles = w.roles.set_index("player_id")
    names = np.array([roles.player_name.get(p, str(p)) for p in w.pid], object)
    labels = np.array([str(l).replace("_", " ") for l in w.label], object)
    pos = np.array([p if isinstance(p, str) else "" for p in w.position], object)
    is_opp = (w.team_id == opp_team_id)
    teams = {True: row.defending_team if row.defending_team_id == opp_team_id else row.attacking_team,
             False: row.attacking_team if row.defending_team_id == opp_team_id else row.defending_team}
    t_contact = float(row.t_contact_s) if pd.notna(row.t_contact_s) else None
    t_end = float(row.t_end_s) if pd.notna(row.t_end_s) else None
    contact_idx = np.where(names == row.contact_player)[0] if isinstance(row.contact_player, str) else []
    ts = w.t_rel / cp_fps()
    # undo the corner frame's mirroring: left corners are drawn on the left (copies; the cached window is shared)
    flip = np.array([1.0, cad.screen_sign(row.side)])
    P, ball = w.P[..., :2] * flip, w.ball.copy()
    ball[:, 1] *= flip[1]

    def team_trace(i, mask, colour, symbol, name):
        return go.Scatter(
            x=P[i][mask, 1], y=P[i][mask, 0], mode="markers+text", name=name, text=pos[mask],
            textfont=dict(size=8, color=GREY), textposition="middle center",
            marker=dict(size=17, color=colour, symbol=symbol, line=dict(color=GREY, width=1.5)),
            customdata=np.stack([names[mask], labels[mask]], -1),
            hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]}<extra>" + name + "</extra>")

    def frame_traces(i):
        lo = max(0, i - 12)
        trail = ball[lo:i + 1]
        b = ball[i]
        z = 0.0 if np.isnan(b[2]) else float(b[2])
        ring = (go.Scatter(x=P[i][contact_idx, 1], y=P[i][contact_idx, 0], mode="markers", hoverinfo="skip",
                           marker=dict(size=30, color="rgba(0,0,0,0)", line=dict(color="#ffffff", width=2.5)),
                           name="First contact")
                if (t_contact is not None and len(contact_idx) and ts[i] >= t_contact)
                else go.Scatter(x=[None], y=[None], mode="markers", name="First contact", hoverinfo="skip",
                                marker=dict(size=30, color="rgba(0,0,0,0)", line=dict(color="#ffffff", width=2.5))))
        return [
            go.Scatter(x=trail[:, 1], y=trail[:, 0], mode="lines", hoverinfo="skip", showlegend=False,
                       line=dict(color="rgba(255,255,255,0.45)", width=2)),
            team_trace(i, ~is_opp, AZURE, "diamond", teams[False]),
            team_trace(i, is_opp, LIME, "circle", teams[True]),
            go.Scatter(x=[b[1]], y=[b[0]], mode="markers", name="Ball",
                       marker=dict(size=9 + min(z, 6) * 2.2, color="#ffffff", line=dict(color="#000", width=1.5)),
                       hovertemplate=f"Ball · height {z:.1f} m<extra></extra>"),
            ring,
            go.Scatter(x=[-HALF_W + 1], y=[VIEW_D - 1.6], mode="text", showlegend=False, hoverinfo="skip",
                       text=[f"<b>{ts[i]:+.1f} s</b>   {_phase(ts[i], t_contact, t_end)}"],
                       textposition="middle right", textfont=dict(size=14, color=LIME)),
        ]

    n = len(w.t_rel)
    start = int(np.argmin(np.abs(w.t_rel)))           # open on the kick
    fig = go.Figure(data=frame_traces(start))

    beyond = int(np.sum(np.nanmin(w.P[:, :, 0], axis=0) > VIEW_D))
    if beyond:
        fig.add_annotation(x=HALF_W - 1, y=VIEW_D - 1.6, text=f"{beyond} player(s) further upfield", showarrow=False,
                           xanchor="right", font=dict(size=10, color=MUTED))
    fig.update_layout(**base_layout(
        height=600, margin=dict(l=8, r=8, t=8, b=8), shapes=pitch_shapes(), uirevision=row.key,
        legend=dict(orientation="h", x=0, y=1.0, yanchor="bottom", font=dict(size=12), bgcolor="rgba(0,0,0,0)")))
    pitch_axes(fig)

    # compact per-frame arrays for the browser-side player (assets/replay.js); trace order = frame_traces()
    def arr(a):
        return [[None if not np.isfinite(v) else round(float(v), 2) for v in r] for r in a]
    lo = [max(0, i - 12) for i in range(n)]
    ring_on = [bool(t_contact is not None and len(contact_idx) and ts[i] >= t_contact) for i in range(n)]
    frames = dict(
        n=n, start=start,
        x=[arr([ball[lo[i]:i + 1, 1] for i in range(n)]), arr(P[:, ~is_opp, 1]), arr(P[:, is_opp, 1]),
           arr(ball[:, 1:2]), arr([P[i][contact_idx, 1] if ring_on[i] else [] for i in range(n)])],
        y=[arr([ball[lo[i]:i + 1, 0] for i in range(n)]), arr(P[:, ~is_opp, 0]), arr(P[:, is_opp, 0]),
           arr(ball[:, 0:1]), arr([P[i][contact_idx, 0] if ring_on[i] else [] for i in range(n)])],
        ball_size=[9 + min(0.0 if np.isnan(z) else float(z), 6) * 2.2 for z in ball[:, 2]],
        clock=[f"<b>{ts[i]:+.1f} s</b>   {_phase(ts[i], t_contact, t_end)}" for i in range(n)],
    )
    return fig, frames


def cp_fps():
    from corner_pipeline import FPS
    return FPS


# ----------------------------------------------------------------------------------------- selected-corner metrics
QUAD = {"controlled": ("Controlled", "controlled"), "unlucky": ("Unlucky", "unlucky"),
        "survived (warning)": ("Survived – warning sign", "survived"),
        "deserved failure": ("Deserved failure", "failure")}


def fact(label, value):
    return html.Div(className="fact", children=[html.Div(label, className="f-l"), html.Div(value, className="f-v")])


def component_fig(row):
    keys = ["O", "C", "D", "R", "CDS_process", "CDS_outcome"]
    labels = ["Organisation", "Contest", "Danger supp.", "Recovery", "Process (O+C)", "Outcome (D+R)"]
    vals = [row[k] for k in keys]
    fig = go.Figure(go.Bar(
        y=labels, x=[0 if pd.isna(v) else v for v in vals], orientation="h",
        marker=dict(color=[MUTED if pd.isna(v) else (GREEN if v >= 0 else BAD) for v in vals], cornerradius=4),
        text=["n/a" if pd.isna(v) else f"{v:+.2f}" for v in vals], textposition="outside", cliponaxis=False,
        textfont=dict(color=TEXT), hovertemplate="%{y}: %{text} SD<extra></extra>"))
    lim = max(1.2, np.nanmax(np.abs(np.array(vals, float))) * 1.3)
    fig.add_vline(x=0, line=dict(color=MUTED, width=1))
    fig.add_hline(y=3.5, line=dict(color=LINE, width=1, dash="dot"))
    fig.update_layout(**base_layout(height=230, margin=dict(l=10, r=34, t=4, b=24), bargap=0.4))
    fig.update_xaxes(range=[-lim, lim], gridcolor="rgba(255,255,255,0.06)", zeroline=False,
                     title=dict(text="SD vs league · right = better defending", font=dict(size=11, color=MUTED)))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return fig


def chain_fig(row):
    steps = [("League base", row.EC_0, "absolute"), ("Set-up", row.dEC_org, "relative"),
             ("Delivery", row.dEC_delivery, "relative"), ("Contest", row.dEC_contest, "relative"),
             ("After contact", row.dEC_post, "relative"), ("Outcome", float(row.shot), "total")]
    fig = go.Figure(go.Waterfall(
        x=[s[0] for s in steps], y=[0 if pd.isna(s[1]) else s[1] for s in steps], measure=[s[2] for s in steps],
        increasing=dict(marker=dict(color=BAD)), decreasing=dict(marker=dict(color=GREEN)),
        totals=dict(marker=dict(color=AZURE)), connector=dict(line=dict(color=LINE, width=1)),
        text=[f"{s[1]:+.2f}" if s[2] == "relative" else f"{s[1]:.2f}" for s in steps], textposition="auto",
        insidetextfont=dict(color=GREY, size=11), outsidetextfont=dict(color=TEXT, size=11), cliponaxis=False,
        hovertemplate="%{x}: %{text}<extra></extra>"))
    fig.update_layout(**base_layout(height=220, margin=dict(l=10, r=10, t=18, b=10), showlegend=False))
    fig.update_yaxes(range=[0, 1.12], tickformat=".0%", gridcolor="rgba(255,255,255,0.06)",
                     title=dict(text="P(shot)", font=dict(size=11, color=MUTED)))
    return fig


def metrics_panel(row):
    q_text, q_cls = QUAD.get(row.quadrant, (str(row.quadrant), "unlucky"))
    cp_name = row.contact_player if isinstance(row.contact_player, str) else "–"
    head = html.Div(className="corner-head", children=[
        html.Div([
            html.Div(row.fixture, className="fixture"),
            html.Div(f"{row.date} · {row.minute}' · {row.attacking_team} attacking, {row.defending_team} defending",
                     className="meta"),
            html.Div(f"Taker {row.taker if isinstance(row.taker, str) else 'unknown'} · {row.side} side · "
                     f"{row.delivery_type} · {row.def_scheme} marking scheme", className="meta"),
        ]),
        html.Div(className="hero", children=[
            html.Div([f"{row.CDS_100:.0f}", html.Small(" /100")], className="num"),
            html.Div("Corner Defence Score", className="note"),
            html.Span(q_text, className=f"badge {q_cls}"),
        ]),
    ])
    facts = html.Div(className="facts", children=[
        fact("First contact", f"{row.first_contact}" + (" · header" if row.contact_header is True else "")),
        fact("Contact player", cp_name),
        fact("Contact zone", row.zone_label),
        fact("Time to contact", f"{fmt(row.t_contact_s, '.1f')} s"),
        fact("Shots / goal", f"{int(row.n_shots)} / {'yes' if row.goal else 'no'}"),
        fact("Sequence xG", fmt(row.xg_seq, ".2f")),
        fact("P(win contact) expected", fmt(row.p_hat, ".0%")),
        fact("Ball secured after", f"{fmt(row.t_secure_s, '.1f')} s" if pd.notna(row.t_secure_s) else "not secured"),
        fact("Shots prevented (EC)", fmt(row.DEC_shots_prevented, "+.2f")),
        fact("Exposure at kick", fmt(row.exposure_kick, ".2f")),
        fact("Unmarked threat", fmt(row.unmarked_threat, ".2f")),
        fact("In box (att / def)", f"{int(row.n_atk_box)} / {int(row.n_def_box)}"),
    ])
    return [
        head, facts,
        html.Div("Score components", className="section-label"),
        dcc.Graph(figure=component_fig(row), config=dict(displayModeBar=False)),
        html.Div("Expected-concession chain: how each phase moved the chance of a shot", className="section-label"),
        dcc.Graph(figure=chain_fig(row), config=dict(displayModeBar=False)),
        html.Div(className="note", children=[
            html.B("Red"), " steps raised P(shot), ", html.B("green"), " steps lowered it. ",
            "Contest source: ", html.B(row.contact_source), " (events first, tracking as fallback). ",
            "Luck = danger suppression minus what O and C predicted (+ = got off lightly, - = unlucky): ", html.B(fmt(row.luck, "+.2f")), "."]),
    ]


def defenders_table(key):
    d = DATA.defenders[DATA.defenders.key == key].copy()
    d = d.sort_values("CDS_player", ascending=False, na_position="last")
    rows = [dict(Player=r.player_name, Role=r.role_label,
                 Positioning=fmt(r.ghost_z, "+.2f"), Deviation=fmt(r.mean_dev_m, ".1f") + " m",
                 FirstContact="won" if r.won_first_contact else ("lost" if r.contest_responsible else "–"),
                 Score=fmt(r.CDS_player, "+.2f")) for r in d.itertuples()]
    return dash_table.DataTable(
        data=rows, columns=[dict(name=n, id=i) for n, i in [
            ("Player", "Player"), ("Set-up role", "Role"), ("Ghost z", "Positioning"),
            ("Avg deviation", "Deviation"), ("Contest", "FirstContact"), ("Player CDS", "Score")]],
        style_as_list_view=True, **TABLE_STYLE,
        style_data_conditional=[
            {"if": {"filter_query": "{Score} contains '+'", "column_id": "Score"}, "color": LIME},
            {"if": {"filter_query": "{Score} contains '-'", "column_id": "Score"}, "color": BAD},
        ])


TABLE_STYLE = dict(
    style_header=dict(backgroundColor=CARD2, color=MUTED, fontWeight="600", border="none",
                      borderBottom=f"1px solid {LINE}", fontSize=11, textTransform="uppercase", letterSpacing=".06em"),
    style_cell=dict(backgroundColor=CARD, color=TEXT, border="none", borderBottom=f"1px solid {LINE}",
                    fontFamily=FONT["family"], fontSize=13, padding="7px 10px", textAlign="left",
                    whiteSpace="nowrap", overflow="hidden", textOverflow="ellipsis", maxWidth=220),
)


# ----------------------------------------------------------------------------------------- layout
def seg(id_, options, value, multi=False):
    comp = dcc.Checklist if multi else dcc.RadioItems
    return comp(id=id_, options=options, value=value, inline=True, className="seg")


def label_opts(values, labels=None):
    return [dict(label=(labels or {}).get(v, str(v).capitalize()), value=v) for v in values]


# ----------------------------------------------------------------------------------------- team summary
N_PERFORMERS = 5
TEAM_AVG = cad.team_averages(DATA)
PLAYER_AVG = cad.player_averages(DATA)
TEAM_METRICS = [  # heading -> (column, label, number format, explanation)
    ("Scores", [
        ("CDS_100", "CDS (0–100)", ".0f", "Corner Defence Score, higher is better"),
        ("O", "Organisation", "+.2f", "SD vs league, higher is better"),
        ("C", "Contest", "+.2f", "SD vs league, higher is better"),
        ("D", "Danger suppression", "+.2f", "SD vs league, higher is better"),
        ("R", "Recovery", "+.2f", "SD vs league, higher is better"),
        ("CDS_process", "Process (O+C)", "+.2f", "SD vs league, higher is better"),
        ("CDS_outcome", "Outcome (D+R)", "+.2f", "SD vs league, higher is better"),
    ]),
    ("Underlying metrics, per corner", [
        ("fc_won", "First contact won", ".0%", "Where the winner is known"),
        ("p_hat", "P(win contact) expected", ".0%", "Expected chance of winning first contact"),
        ("t_contact_s", "Time to contact (s)", ".1f", "Seconds from kick to first contact"),
        ("n_shots", "Shots conceded", ".2f", "Shots conceded per corner"),
        ("goal", "Goals conceded", ".2f", "Share of corners ending in a goal conceded"),
        ("xg_seq", "Sequence xG", ".3f", "xG conceded per corner (geometric proxy)"),
        ("t_secure_s", "Ball secured after (s)", ".1f", "Only corners where the ball was secured"),
        ("DEC_shots_prevented", "Shots prevented (EC)", "+.2f", "Versus expectation, higher is better"),
        ("exposure_kick", "Exposure at kick", ".2f", "Lower is better"),
        ("unmarked_threat", "Unmarked threat", ".2f", "Lower is better"),
        ("luck", "Luck", "+.2f", "Danger suppression minus what O and C predicted (+ = got off lightly, - = unlucky)"),
        ("n_atk_box", "Attackers in box", ".1f", "At the kick"),
        ("n_def_box", "Defenders in box", ".1f", "At the kick"),
    ]),
]


def performers_list(title, players):
    return html.Div([
        html.Div(title, className="section-label"),
        html.Table(className="performers", children=[
            html.Thead(html.Tr([html.Th("Player"), html.Th("Corners"), html.Th("Avg CDS")])),
            html.Tbody([html.Tr([
                html.Td(p.player), html.Td(p.corners),
                html.Td(f"{p.avg:+.2f}", className="better" if p.avg >= 0 else "worse")])
                for p in players.itertuples()])])])


def team_summary(team):
    """Best/worst players and average metrics for one team, over every corner it defended (ignores the filters)."""
    p = PLAYER_AVG[(PLAYER_AVG.defending_team == team) & PLAYER_AVG.ranked].sort_values("avg", ascending=False)
    k = min(N_PERFORMERS, len(p) // 2)                  # never list one player on both sides
    n = int((C.defending_team == team).sum())
    avg, league = TEAM_AVG.loc[team], TEAM_AVG.loc["League"]
    metrics = []
    for heading, items in TEAM_METRICS:
        metrics += [html.Div(heading, className="section-label"),
                    html.Div(className="facts summary-facts", children=[
                        html.Div(className="fact", title=tip, children=[
                            html.Div(label, className="f-l"), html.Div(fmt(avg[col], spec), className="f-v"),
                            html.Div(f"League {fmt(league[col], spec)}", className="f-foot")])
                        for col, label, spec, tip in items])]
    return [
        html.H3(f"{team} summary"),
        html.Div(f"Averages over all {n} corners {team} defended. Only the Opposition choice changes this section.",
                 className="sub"),
        html.Div(className="summary-grid", children=[
            html.Div([
                html.Div(className="performers-pair", children=[
                    performers_list("Best performers", p.head(k)), performers_list("Worst performers", p.iloc[::-1].head(k))]),
                html.Div("Average player CDS, 0 = league average. Players need a score in at least a third of the team's "
                         "corners (minimum 3) to be listed.", className="note")]),
            html.Div(metrics)]),
    ]


# Sorting of the corners table. Outcome sorts by severity (no shot < shot < goal), not alphabetically.
OUTCOME_RANK = {"No shot": 0, "Shot": 1, "Goal": 2}
SORT_COLUMNS = {"cds": "CDS_100", "xg": "xg_seq"}       # table column -> data column, where the names differ
CORNER_ROW_STYLE = [
    {"if": {"filter_query": "{outcome} = 'Goal'", "column_id": "outcome"}, "color": BAD, "fontWeight": "700"},
    {"if": {"filter_query": "{outcome} = 'Shot'", "column_id": "outcome"}, "color": WARN},
    {"if": {"state": "active"}, "backgroundColor": DAZURE, "border": f"1px solid {LIME}"},
]


def sort_corners(f, sort_by, opp_col):
    """Sort by the chosen column; ties (and no choice) stay in match-date order."""
    if not sort_by:
        return f
    col, asc = sort_by[0]["column_id"], sort_by[0]["direction"] == "asc"
    name = opp_col if col == "opponent" else SORT_COLUMNS.get(col, col)
    key = (lambda s: s.map(OUTCOME_RANK)) if col == "outcome" else None
    return f.sort_values(name, ascending=asc, key=key, kind="stable", na_position="last")


app = Dash(__name__, title="Cornerscope", suppress_callback_exceptions=True)
app.index_string = app.index_string.replace(
    "{%favicon%}", f'<link rel="icon" type="image/svg+xml" href="{app.get_asset_url("scope.svg")}">')
zones_present = [z for z in cad.ZONE_ORDER if z in set(C.zone)]

app.layout = html.Div([
    html.Div(className="sc-header", children=[
        html.Div(className="sc-logo", role="img", **{"aria-label": "Cornerscope"}, children=[
            "Corner", html.Span(["sc", html.Img(src=app.get_asset_url("scope.svg"), alt="o"), "pe"])]),
        html.Div("Opposition corner analysis", className="sc-title"),
        html.Div(className="spacer"),
        html.Div(f"A-League · {len(DATA.matches)} matches · {len(C)} corners", className="tag"),
    ]),
    html.Div(className="sc-subbar", children=html.Div(className="filters", children=[
        html.Div(className="filter wide", children=[
            html.Label("Opposition", className="flabel"),
            dcc.Dropdown(id="f-team", options=[dict(label=t, value=t) for t in DATA.teams], value=DEFAULT_TEAM,
                         clearable=False)]),
        html.Div(className="filter", children=[
            html.Label("Their corners", className="flabel"),
            seg("f-role", [dict(label="Defending", value="defending"), dict(label="Attacking", value="attacking")],
                "defending")]),
        html.Div(className="filter", children=[
            html.Label("Delivery type", className="flabel"),
            seg("f-delivery", label_opts(sorted(C.delivery_type.unique())), sorted(C.delivery_type.unique()), multi=True)]),
        html.Div(className="filter", children=[
            html.Label("Corner side", className="flabel"),
            seg("f-side", label_opts(["Left", "Right"]), ["Left", "Right"], multi=True)]),
        html.Div(className="filter wide", children=[
            html.Label("First-contact zone", className="flabel"),
            dcc.Dropdown(id="f-zone", options=[dict(label=cad.ZONE_LABELS[z], value=z) for z in zones_present],
                         value=[], multi=True, placeholder="All zones")]),
        html.Div(className="filter", children=[
            html.Label("Defensive scheme", className="flabel"),
            seg("f-scheme", label_opts(["man", "mixed", "zonal"]), ["man", "mixed", "zonal"], multi=True)]),
    ])),
    html.Div(className="page", children=[
        html.Div(id="summary", className="card"),
        html.Div(id="kpis", className="kpis"),
        html.Div(className="grid-2", children=[
            html.Div(className="card", children=[
                html.H3("First-contact map"),
                html.Div("Where each corner was first met, by outcome. Click a marker to load the corner.",
                         className="sub"),
                dcc.Graph(id="contact-map", config=dict(displayModeBar=False)),
            ]),
            html.Div(className="card", children=[
                html.H3("Corners"),
                html.Div("Click a row to watch it. Click a column heading to sort.", className="sub"),
                dash_table.DataTable(
                    id="corner-table", sort_action="custom", sort_mode="single", sort_by=[], page_size=10, style_as_list_view=True,
                    columns=[dict(name=n, id=i) for n, i in [
                        ("Date", "date"), ("Min", "minute"), ("Opponent", "opponent"), ("Side", "side"),
                        ("Delivery", "delivery_type"), ("Zone", "zone_label"), ("1st contact", "first_contact"),
                        ("Outcome", "outcome"), ("xG", "xg"), ("Def. score", "cds")]],
                    **TABLE_STYLE,
                    style_data_conditional=CORNER_ROW_STYLE),
                html.Div("Component profile of the filtered corners", className="section-label"),
                dcc.Graph(id="profile", config=dict(displayModeBar=False)),
            ]),
        ]),
        html.Div(className="grid-main", children=[
            html.Div(className="card", children=[
                html.H3("Corner replay"),
                html.Div("10 Hz tracking from 1.5 s before the kick to 15 s after. Press play, use ⏮ ⏭ "
                         "to step 0.1 s at a time, or drag the slider. Seen from behind the attack: left corners are taken from the left, right corners from the right.",
                         className="sub"),
                dcc.Loading(dcc.Graph(id="replay", config=dict(displayModeBar=False)), color=LIME, type="dot"),
                html.Div(className="player", children=[
                    html.Button("⏮", id="btn-back", className="pbtn", title="Back one frame (0.1 s)"),
                    html.Button("▶ Play", id="btn-play", className="pbtn play"),
                    html.Button("⏭", id="btn-fwd", className="pbtn", title="Forward one frame (0.1 s)"),
                    dcc.RadioItems(id="speed", options=[dict(label=f"{s}×", value=s) for s in (0.25, 0.5, 1, 2)],
                                   value=1, inline=True, className="seg"),
                    html.Div(className="pslider", children=dcc.Slider(
                        id="frame-slider", min=0, max=1, step=1, value=0, updatemode="drag",
                        marks=None, tooltip=None)),
                ]),
                dcc.Store(id="replay-frames"), dcc.Store(id="replay-dummy"),
                dcc.Interval(id="replay-tick", interval=100, disabled=True),
                html.Div(className="legend-row", children=[
                    html.Span([html.Span(className="sw", style={"background": LIME}), "Opposition (circle)"]),
                    html.Span([html.Span(className="sw dia", style={"background": AZURE}), "Their opponent (diamond)"]),
                    html.Span([html.Span(className="sw", style={"background": "#fff"}), "Ball (grows with height)"]),
                    html.Span([html.Span(className="sw", style={"border": "2px solid #fff"}), "First-contact player"]),
                ]),
            ]),
            html.Div(className="card", children=[
                html.H3("Scoring metrics"),
                html.Div(id="metrics"),
            ]),
        ]),
        html.Div(className="card", children=[
            html.H3("Defender scores for this corner"),
            html.Div("Ghost z = how far the defender's set-up was from the learned reference (ghost) position; "
                     "lower is better. Player CDS combines organisation, contest, danger and recovery; "
                     "counter-cover players are not scored.", className="sub"),
            html.Div(id="defenders"),
        ]),
        html.Div(className="note", children=[
            "Data: SkillCorner A-League open data (broadcast tracking + dynamic events). Scores from corner_cds.py "
            "(out-of-fold). xG is a geometric proxy because the event data has no xG. With roughly 10 corners per team, "
            "treat team-level figures as indicative only."]),
    ]),
    dcc.Store(id="sel-key"),
])


# ----------------------------------------------------------------------------------------- callbacks
FILTERS = [Input("f-team", "value"), Input("f-role", "value"), Input("f-delivery", "value"),
           Input("f-zone", "value"), Input("f-side", "value"), Input("f-scheme", "value")]


@app.callback(Output("kpis", "children"), Output("corner-table", "data"), Output("profile", "figure"),
              Output("corner-table", "active_cell"), Output("corner-table", "page_current"),
              *FILTERS, Input("corner-table", "sort_by"))
def update_overview(team, role, deliveries, zones, sides, schemes, sort_by):
    f = filter_corners(team, role, deliveries, zones, sides, schemes)
    opp_col = "attacking_team" if role == "defending" else "defending_team"
    rows = [dict(id=r.key, date=r.date, minute=r.minute, opponent=getattr(r, opp_col), side=r.side,
                 delivery_type=r.delivery_type, zone_label=r.zone_label, first_contact=r.first_contact,
                 outcome=r.outcome, xg=round(r.xg_seq, 2), cds=round(r.CDS_100))
            for r in sort_corners(f, sort_by, opp_col).itertuples()]
    # the active cell is a position, not a corner, so clear it when the rows move (the selected row keeps its highlight)
    return build_kpis(f, role), rows, profile_fig(f, role), None, 0


@app.callback(Output("summary", "children"), Input("f-team", "value"))
def update_summary(team):
    return team_summary(team)


@app.callback(Output("corner-table", "style_data_conditional"), Input("sel-key", "data"))
def highlight_selected(key):
    return CORNER_ROW_STYLE + ([{"if": {"filter_query": f"{{id}} = '{key}'"}, "backgroundColor": DAZURE}] if key else [])


@app.callback(Output("sel-key", "data"),
              Input("corner-table", "active_cell"), Input("contact-map", "clickData"), Input("corner-table", "data"),
              State("sel-key", "data"))
def select_corner(cell, click, rows, current):
    keys = [r["id"] for r in rows or []]
    trig = ctx.triggered_id
    if trig == "corner-table" and ctx.triggered[0]["prop_id"].endswith("active_cell") and cell:
        return cell.get("row_id") or keys[cell["row"]]
    if trig == "contact-map" and click:
        k = click["points"][0].get("customdata")
        if k in keys:
            return k
    if current in keys:
        return no_update
    return keys[0] if keys else None


@app.callback(Output("contact-map", "figure"), *FILTERS, Input("sel-key", "data"))
def update_map(team, role, deliveries, zones, sides, schemes, key):
    return contact_map(filter_corners(team, role, deliveries, zones, sides, schemes), key)


@app.callback(Output("replay", "figure"), Output("replay-frames", "data"), Output("frame-slider", "max"),
              Output("frame-slider", "marks"),
              Output("metrics", "children"), Output("defenders", "children"),
              Input("sel-key", "data"), State("f-team", "value"))
def update_selected(key, team):
    if not key:
        empty = go.Figure().update_layout(**base_layout(height=600, shapes=pitch_shapes()))
        pitch_axes(empty)
        return empty, None, 1, None, html.Div("No corner selected.", className="note"), None
    row = C[C.key == key].iloc[0]
    opp_id = row.defending_team_id if row.defending_team == team else row.attacking_team_id
    fig, frames = corner_animation(row, opp_id)
    w = cad.window_for(DATA, key)
    marks = {int(i): dict(label=f"{int(t // 10):+d}s" if t else "kick", style=dict(color=MUTED, fontSize="10px"))
             for i, t in enumerate(w.t_rel) if t % 20 == 0}
    return fig, frames, frames["n"] - 1, marks, metrics_panel(row), defenders_table(key)


# browser-side player: assets/replay.js (moves points with Plotly.restyle, no server round trip per frame)
app.clientside_callback(
    "function(tick, play, back, fwd, frames, value, disabled) {"
    " return window.cornerReplay.control(tick, play, back, fwd, frames, value, disabled); }",
    Output("frame-slider", "value"), Output("replay-tick", "disabled"), Output("btn-play", "children"),
    Input("replay-tick", "n_intervals"), Input("btn-play", "n_clicks"), Input("btn-back", "n_clicks"),
    Input("btn-fwd", "n_clicks"), Input("replay-frames", "data"),
    State("frame-slider", "value"), State("replay-tick", "disabled"))
app.clientside_callback(
    "function(value, frames) { return window.cornerReplay.render(value, frames); }",
    Output("replay-dummy", "data"), Input("frame-slider", "value"), State("replay-frames", "data"))
app.clientside_callback(
    "function(speed) { return Math.round(100 / speed); }",
    Output("replay-tick", "interval"), Input("speed", "value"))


if __name__ == "__main__":
    app.run(debug=False, port=int(os.environ.get("PORT", 8050)))
