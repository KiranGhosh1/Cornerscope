"""
corner_cds.py
=============
Corner Defence Score (CDS): scores how well a corner was defended, per corner, per team and per defender.
Design document: `Corner_Defence_Score_Framework.md`.  Builds directly on the existing pipeline:

    corner_pipeline.py   CornerWindow (tracking around the kick, roles, marking, first contact, event summary)
    corner_ghosting.py   Ctx (interpolated tracking, pre-kick roles), ghost roll-outs, DevStats (ghost z per defender)

What is scored (higher = BETTER defending everywhere in this module; note DES in corner_ghosting is the opposite)
-----------------------------------------------------------------------------------------------------------------
O  Organisation       ghost error of each defender, weighted by the danger of what he is responsible for
                      + exposure of the *likely* delivery space at the kick (arrival-time race, prior delivery density)
                      + dangerous attackers left unmarked at the kick
C  Contest            first contact won minus its expectation given the delivery (cross-fitted logistic), plus how
                      tightly the attacker was contested when the defence lost it
D  Danger suppression -(probability the sequence's shots score) - nu * (danger reached without a shot) + pressure credit
R  Recovery           how fast possession was secured, value of clearances, second balls, line step-up
CDS = weighted mean of the standardised components (0.30 / 0.25 / 0.30 / 0.15), renormalised over the components that
      exist for that corner.  Also: process (O, C) vs outcome (D, R) split, a "luck" residual and a quadrant label.

EC-lite (advanced version, sized for a few hundred corners)
-----------------------------------------------------------
Cross-fitted logistic models of P(shot in sequence) at the kick (EC_k) and at first contact (EC_c) give a
telescoping chain  shot - EC_0 = d_org + d_delivery + d_contest + d_post.  The ghost model enters as a counterfactual:
EC at the ghost time with every defender moved to his ghost position, and an exact Shapley split of
EC(actual) - EC(ghost) over the defenders, with the leftover "system" (coordination) term.

DATA NOTES
----------
* SkillCorner dynamic events carry no xG / post-shot xG.  Shots get a transparent geometric xG proxy (`xg_geometric`);
  pass `xg_fn=` to plug in a real model.  There is no goalkeeper component, because there is no PSxG.
* Blocks are not labelled in the events, so D does not separate blocked shots.
* The recovery phase needs tracking after the kick: build windows with `process_all(..., post=150)` (15 s).  With the
  default 6 s windows R is computed on what is there and its missing parts are skipped.
"""
from __future__ import annotations

import itertools
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr

import corner_ghosting as cg
from corner_pipeline import FPS, RCFG, match_files

DT = 1.0 / FPS
GOAL_HALF = 3.66


# =====================================================================================================
# 0. configuration
# =====================================================================================================
@dataclass(frozen=True)
class CDSCfg:
    t_max_s: float = 15.0              # sequence ends at the latest this long after the kick
    # ---- component weights (expert prior, see framework section 3) ----
    w_O: float = 0.30
    w_C: float = 0.25
    w_D: float = 0.30
    w_R: float = 0.15
    # ---- organisation ----
    lam_ghost: float = 0.5             # weights of the O sub-terms (applied to their z-scores)
    lam_exposure: float = 0.3
    lam_unmarked: float = 0.2
    v_max: float = 7.0                 # m/s, arrival-time model
    react_s: float = 0.5               # s, keep current velocity for this long, then run straight at v_max
    race_scale_s: float = 0.3          # s, softness of the arrival race sigma((tau_D - tau_A)/s)
    kde_bw_m: float = 2.5              # prior delivery-density bandwidth
    unmarked_radius: float = 2.0       # attacker with no outfield defender within this at the kick = unmarked
    min_threat: float = 0.02           # floor on a defender's threat weight
    # ---- contest ----
    eta_pressure: float = 0.5
    pressure_scale_m: float = 1.0      # P = exp(-d_nearest_defender / scale) at a lost first contact
    # ---- danger suppression ----
    nu_noshot: float = 0.5             # weight of danger reached without a shot
    gamma_pressure: float = 1.0        # weight of the shot-pressure credit
    shot_pressure_max: float = 0.4     # tight pressure removes at most this share of a shot's xG
    shot_pressure_scale_m: float = 1.5
    # ---- recovery ----
    rho: tuple = (0.35, 0.35, 0.20, 0.10)   # secure speed, clearance value, second ball, step-up
    secure_tau_s: float = 4.0
    cleared_credit: float = 0.5        # ball cleared beyond `cleared_depth` without secured possession
    cleared_depth: float = 35.0
    clear_look_s: float = 1.5          # clearance value = V(ball at touch) - V(ball this long after)
    stepup_s: float = 2.0
    touch_radius: float = 1.2
    touch_max_z: float = 2.5
    touch_gap: int = 5                 # frames; same player touching again after this gap = new touch
    # ---- responsibility ----
    marker_share: float = 0.6          # shooter's pre-kick marker carries this share of a shot, nearest defender the rest
    # ---- models ----
    logit_C: float = 0.5               # L2 strength (smaller = stronger shrinkage); data are small
    n_splits: int = 5
    seed: int = 0


COMPONENTS = ("O", "C", "D", "R")


# =====================================================================================================
# 1. geometry helpers
# =====================================================================================================
def goal_angle(d, y):
    """Angle (rad) subtended by the goal mouth from (d, y) in the corner frame (goal centre at (0, 0))."""
    d = np.maximum(np.asarray(d, float), 0.3)
    y = np.asarray(y, float)
    a = np.arctan2(2 * GOAL_HALF * d, d ** 2 + y ** 2 - GOAL_HALF ** 2)
    return np.where(a < 0, a + np.pi, a)


def xg_geometric(d, y, header=False):
    """Transparent location-only xG proxy:  logit = -1.6 + 1.6*angle - 0.10*distance - 0.7*header.
    Penalty spot foot ~0.16, six-yard centre foot ~0.43 / header ~0.27, edge of box ~0.06.  NOT a fitted model:
    replace via `CornerDefenceScorer(xg_fn=...)` when a real xG model is available."""
    d, y = np.asarray(d, float), np.asarray(y, float)
    logit = -1.6 + 1.6 * goal_angle(d, y) - 0.10 * np.hypot(d, y) - 0.7 * np.asarray(header, float)
    return 1.0 / (1.0 + np.exp(-logit))


def location_value(d, y, header=False):
    """Danger of the ball being at (d, y) = xG of a shot from there (0 outside a sensible shooting range)."""
    v = xg_geometric(d, y, header)
    return np.where(np.isfinite(v), v, 0.0)


def arrival_times(pos, vel, targets, cfg: CDSCfg):
    """(n, 2) players, (m, 2) targets -> (n, m) seconds to reach each target: keep the current velocity for
    `react_s`, then run straight at `v_max`.  Missing players -> +inf."""
    p = pos + np.nan_to_num(vel) * cfg.react_s
    dist = np.hypot(p[:, None, 0] - targets[None, :, 0], p[:, None, 1] - targets[None, :, 1])
    t = cfg.react_s + dist / cfg.v_max
    return np.where(np.isfinite(t), t, np.inf)


def _sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def _wmean(vals, wts):
    """Weighted mean over the finite entries (weights renormalised); NaN if none."""
    v, w = np.asarray(vals, float), np.asarray(wts, float)
    ok = np.isfinite(v) & (w > 0)
    return float((v[ok] * w[ok]).sum() / w[ok].sum()) if ok.any() else np.nan


class DeliveryPrior:
    """Where corners are usually played (first-contact ball position, corner frame), as a smoothed density on a 1 m
    grid over the danger area.  Unsupervised (no outcomes), fitted on the reference corners."""

    def __init__(self, cfg: CDSCfg):
        self.cfg = cfg
        dd, yy = np.meshgrid(np.arange(0.5, 20.5, 1.0), np.arange(-21.5, 22.5, 1.0), indexing="ij")
        self.grid = np.column_stack([dd.ravel(), yy.ravel()])

    def fit(self, points):
        pts = np.asarray([p for p in points if np.isfinite(p).all() and p[0] <= 25], float)
        if len(pts) < 5:                                   # no data: flat over the six-yard box / penalty spot area
            dens = location_value(self.grid[:, 0], self.grid[:, 1])
        else:
            bw = self.cfg.kde_bw_m
            d2 = ((self.grid[:, None, :] - pts[None, :, :]) ** 2).sum(-1)
            dens = np.exp(-0.5 * d2 / bw ** 2).sum(1)
        self.p = dens / dens.sum()
        self.n_points = len(pts)
        return self


# =====================================================================================================
# 2. events
# =====================================================================================================
EV_COLS = ["frame_start", "frame_end", "event_type", "event_subtype", "team_id", "player_id", "player_name",
           "start_type", "end_type", "x_start", "y_start", "x_end", "y_end", "is_header", "pass_outcome",
           "duration", "game_interruption_after", "lead_to_goal", "xshot_player_possession_max"]


def load_events(match_ids, data_root) -> dict:
    """match_id -> dynamic events (only the columns used here)."""
    out = {}
    for mid in match_ids:
        f = match_files(int(mid), data_root)["events"]
        if f.is_file():
            out[int(mid)] = pd.read_csv(f, usecols=lambda c: c in EV_COLS, low_memory=False)
    return out


def sequence_events(ev: pd.DataFrame, w, t_max_s: float) -> pd.DataFrame:
    """Events from the kick to kick + t_max, with team role ('att' / 'def') and corner-frame coordinates.
    Event coordinates are normalised so each team attacks +x; the corner frame has the attacked goal at d = 0."""
    if ev is None or ev.empty:
        return pd.DataFrame(columns=EV_COLS + ["role", "t_s", "d_start", "y_start_c", "d_end", "y_end_c"])
    k = int(w.kick_frame)
    e = ev[(ev.frame_start >= k) & (ev.frame_start <= k + int(t_max_s * FPS))].copy()
    if e.empty:
        return e.assign(role=[], t_s=[], d_start=[], y_start_c=[], d_end=[], y_end_c=[])
    att = e.team_id.to_numpy() == w.meta.get("atk_team_id")
    sx = 1.0 if w.corner[1] == "R" else -1.0
    sy = 1.0 if w.corner[0] == "T" else -1.0
    sgn = np.where(att, 1.0, -1.0)
    e["role"] = np.where(att, "att", "def")
    e["t_s"] = (e.frame_start - k) * DT
    e["d_start"] = w.L / 2 - sgn * e.x_start
    e["d_end"] = w.L / 2 - sgn * e.x_end
    e["y_start_c"] = sgn * e.y_start * sx * sy
    e["y_end_c"] = sgn * e.y_end * sx * sy
    return e.sort_values("frame_start")


# =====================================================================================================
# 3. per-corner raw measurements (no fitted models except the delivery prior)
# =====================================================================================================
@dataclass
class CornerRaw:
    key: tuple
    row: dict                   # corner-level raw features
    players: pd.DataFrame       # one row per defender
    shap_input: dict            # what the ghost-counterfactual EC needs


def _velocity(ctx, k, lag=3):
    return (ctx.P[k] - ctx.P[max(k - lag, 0)]) / (lag * DT)


def touch_chain(ctx, k_from, k_to, cfg: CDSCfg):
    """Touches from tracking: frames where a player is within `touch_radius` of a playable, *really tracked* ball.
    Returns a list of (frame_index, player_row)."""
    w, out, last = ctx.w, [], None
    for k in range(max(k_from, 0), min(k_to, len(w.t_rel) - 1) + 1):
        b = w.ball[k]
        if not np.isfinite(b[:2]).all() or (np.isfinite(b[2]) and b[2] > cfg.touch_max_z):
            continue
        dist = np.hypot(ctx.P[k, :, 0] - b[0], ctx.P[k, :, 1] - b[1])
        dist = np.where(np.isfinite(dist), dist, np.inf)
        j = int(dist.argmin())
        if dist[j] > cfg.touch_radius:
            continue
        if last is None or j != last[1] or k - last[0] > cfg.touch_gap:
            out.append((k, j))
        last = (k, j)
    return out


def reconcile_window(w, e: pd.DataFrame, cfg: CDSCfg = CDSCfg()):
    """Who really made first contact.  Returns (frames after kick, player row or -1, 'attack'/'defence'/None, source).

    The tracking rule in `find_first_contact` (closest player to a playable ball) is fragile on broadcast tracking: at
    a header the ball's 2-D position often sits closer to the marker than to the attacker, and many sequences have a
    shot BEFORE the detected contact.  The dynamic events label the corner's first receiver directly
    (`corner_reception` / `corner_interception`), so an early event possession overrides tracking.  On the 141 corners
    here: events say attacker -> 68% of sequences have a shot, defender -> 14%; tracking alone inverts that pattern.
    Always judged against the ORIGINAL tracking result (kept in meta["_trk_contact"]), so it is idempotent."""
    k0, T = int(np.flatnonzero(w.t_rel == 0)[0]), len(w.t_rel)
    o = w.meta.get("_trk_contact")
    if o is None:
        crow = np.flatnonzero(w.roles.is_first_contact.to_numpy(bool)) if "is_first_contact" in w.roles else []
        o = dict(tc_rel=int(w.tc_rel), row=int(crow[0]) if len(crow) else -1, found=bool(w.contact_found),
                 side=w.meta.get("contact_side"), player=w.meta.get("contact_player"))
    tc_trk = int(np.clip(o["tc_rel"], 0, T - 1 - k0))
    trk = (tc_trk, o["row"], o["side"] if o["found"] else None, "tracking")
    if e is None or not len(e):
        return trk
    taker = w.meta.get("taker_id")
    pp = e[(e.event_type == "player_possession") & (e.t_s >= 0.2) & (e.player_id != taker)]
    if not len(pp):
        return trk
    f = pp.iloc[0]
    corner_start = str(f.start_type).startswith("corner_")
    if f.t_s > tc_trk * DT + (1.0 if corner_start else 0.5):
        return trk                                                   # event is a later touch; keep tracking
    tc = int(np.clip(round(f.t_s * FPS), 0, T - 1 - k0))
    row = np.flatnonzero(w.pid.astype(int) == int(f.player_id)) if pd.notna(f.player_id) else []
    return tc, int(row[0]) if len(row) else -1, "attack" if f.role == "att" else "defence", "events"


def reconcile_contact(ctx, e: pd.DataFrame, cfg: CDSCfg):
    return reconcile_window(ctx.w, e, cfg)


def apply_event_contact(windows, events: dict, cfg: CDSCfg = CDSCfg()) -> pd.DataFrame:
    """Overwrite each CornerWindow's first contact with the event-reconciled one, IN PLACE, before
    `cg.prepare_contexts`.  Changes w.tc_rel, w.contact_found, roles.is_first_contact and meta contact_side /
    contact_player / contact_source, so DES (`contact_loss`, exposure at contact, ghost horizon) uses it too.
    The tracking result is kept in meta["_trk_contact"]; calling this twice gives the same answer.
    Returns one row per corner: tracking vs final label."""
    rows = []
    for w in windows:
        crow0 = np.flatnonzero(w.roles.is_first_contact.to_numpy(bool)) if "is_first_contact" in w.roles else []
        w.meta.setdefault("_trk_contact", dict(
            tc_rel=int(w.tc_rel), row=int(crow0[0]) if len(crow0) else -1, found=bool(w.contact_found),
            side=w.meta.get("contact_side"), player=w.meta.get("contact_player")))
        o = w.meta["_trk_contact"]
        e = sequence_events(events.get(w.match_id), w, cfg.t_max_s)
        tc, row, side, src = reconcile_window(w, e, cfg)
        w.tc_rel = tc if src == "events" else o["tc_rel"]
        w.contact_found = side is not None
        first = np.zeros(len(w.pid), bool)
        if row >= 0:
            first[row] = True
        w.roles = w.roles.assign(is_first_contact=first)
        w.meta["contact_side"] = side
        w.meta["contact_source"] = src
        if src == "events":
            w.meta["contact_player"] = (w.roles.player_name.iloc[row] if row >= 0 and "player_name" in w.roles
                                        else None)
        else:
            w.meta["contact_player"] = o["player"]
        rows.append(dict(match_id=w.match_id, phase_index=w.phase_index, tracking_side=o["side"] if o["found"] else None,
                         final_side=side, source=src, tracking_t_s=o["tc_rel"] * DT, final_t_s=w.tc_rel * DT))
    out = pd.DataFrame(rows)
    out["changed_side"] = out.tracking_side.fillna("none") != out.final_side.fillna("none")
    return out


def _exposure_open(att_xy, def_xy, ball_xy, scfg: cg.ScoreCfg):
    """Attacker openness x proximity to ball (same definition as corner_ghosting.exposure_at_contact), vectorised over
    defender configurations: def_xy (..., m, 2) -> (...,) exposure."""
    if len(att_xy) == 0:
        return np.zeros(def_xy.shape[:-2])
    dd = np.hypot(att_xy[:, None, 0] - def_xy[..., None, :, 0], att_xy[:, None, 1] - def_xy[..., None, :, 1])
    nd = np.nanmin(np.where(np.isfinite(dd), dd, np.inf), axis=-1)
    open_ = np.clip((nd - scfg.open_lo) / (scfg.open_hi - scfg.open_lo), 0, 1)
    db = np.hypot(att_xy[:, 0] - ball_xy[0], att_xy[:, 1] - ball_xy[1])
    return (open_ * np.exp(-db / scfg.expo_scale)).sum(-1)


def corner_raw(ctx, roll, dev_stats, ev, prior: DeliveryPrior, cfg: CDSCfg, scfg: cg.ScoreCfg, xg_fn) -> CornerRaw:
    w, rc = ctx.w, RCFG
    k0, T = ctx.k0, len(w.t_rel)
    n_def = len(ctx.def_idx)
    side = w.side
    pid = w.pid.astype(int)
    roles = w.roles
    is_taker = roles.label.to_numpy(object) == "taker"
    gk_mask = ctx.family == "gk"
    out_def = ctx.def_idx[~gk_mask]

    # ------------------------------------------------------------------ O: organisation at the kick
    _, dtab = cg.corner_tables([roll], dev_stats, scfg)
    gz = dtab.ghost_z.to_numpy(float)
    role_w = dtab.weight.to_numpy(float)
    P0, V0 = ctx.P[k0], _velocity(ctx, k0)
    att_rows = ctx.att_idx
    ref = P0[ctx.def_idx].copy()
    has_mark = ctx.mark >= 0
    if len(att_rows):
        ref[has_mark] = P0[att_rows[ctx.mark[has_mark]]]
    threat = np.maximum(location_value(ref[:, 0], ref[:, 1], header=True), cfg.min_threat)
    pi = role_w * threat
    ghost_wz = _wmean(gz, pi)

    grid = prior.grid
    tD = arrival_times(P0[ctx.def_idx], V0[ctx.def_idx], grid, cfg).min(0)
    tA = arrival_times(P0[att_rows], V0[att_rows], grid, cfg).min(0) if len(att_rows) else np.full(len(grid), np.inf)
    race = _sig((tD - tA) / cfg.race_scale_s)                       # P(attackers get there first)
    exposure_kick = float((prior.p * race).sum())

    unmarked = 0.0
    for a in att_rows:
        d_, y_ = P0[a]
        if not (np.isfinite(d_) and d_ <= rc.box_depth and abs(y_) <= rc.box_half_width):
            continue
        nd = np.nanmin(np.hypot(P0[out_def, 0] - d_, P0[out_def, 1] - y_)) if len(out_def) else np.inf
        if nd > cfg.unmarked_radius:
            unmarked += float(location_value(d_, y_, header=True))

    # ------------------------------------------------------------------ C: first contact
    e = sequence_events(ev, w, cfg.t_max_s)
    tc, crow, cside, c_source = reconcile_contact(ctx, e, cfg)
    kc = k0 + tc
    W = 1.0 if cside == "defence" else 0.0 if cside == "attack" else np.nan
    cball = ctx.B[kc]
    c_d, c_y = float(cball[0]), float(cball[1])
    c_header = bool(np.isfinite(cball[2]) and cball[2] >= rc.header_min_z)
    c_val = float(location_value(c_d, c_y, header=c_header))
    tgt = np.array([[c_d, c_y]])
    tDc = arrival_times(P0[ctx.def_idx], V0[ctx.def_idx], tgt, cfg).min()
    tAc = arrival_times(P0[att_rows], V0[att_rows], tgt, cfg).min() if len(att_rows) else np.inf
    adv_c = float(np.clip(tAc - tDc, -3, 3))                         # > 0: defence gets there first
    press, resp_c = np.nan, -1
    if W == 0 and crow >= 0:
        dd = np.hypot(ctx.P[kc, out_def, 0] - ctx.P[kc, crow, 0], ctx.P[kc, out_def, 1] - ctx.P[kc, crow, 1])
        if np.isfinite(dd).any():
            press = float(np.exp(-np.nanmin(dd) / cfg.pressure_scale_m))
            nearest = int(out_def[np.nanargmin(dd)])
        else:
            nearest = -1
        mb = int(roles.marked_by_id.iloc[crow]) if "marked_by_id" in roles else -1
        resp_c = int(np.flatnonzero(pid == mb)[0]) if mb >= 0 and (pid == mb).any() else nearest
    elif W == 1 and crow >= 0:
        resp_c = crow

    # ------------------------------------------------------------------ sequence end + recovery (tracking + events)
    k_max = min(T - 1, k0 + int(cfg.t_max_s * FPS))
    dpos = e[(e.role == "def") & (e.event_type == "player_possession")] if len(e) else e
    secure_ev = dpos[((dpos.end_type == "pass") & (dpos.pass_outcome == "successful"))
                     | dpos.end_type.isin(["foul_suffered"]) | (dpos.duration.fillna(0) >= 1.0)] if len(dpos) else dpos
    t_secure = float(secure_ev.t_s.iloc[0]) if len(secure_ev) else np.inf
    inter = e[e.game_interruption_after.notna()] if len(e) else e
    t_inter = float(((inter.frame_end - w.kick_frame) * DT).iloc[0]) if len(inter) else np.inf

    chain = touch_chain(ctx, kc + 3, k_max, cfg)
    t_clear_far = np.inf
    for k in range(kc, k_max + 1):
        if np.isfinite(w.ball[k, 0]) and w.ball[k, 0] > cfg.cleared_depth:
            t_clear_far = (k - k0) * DT
            break
    for (ka, ja), (kb, jb) in zip(chain, chain[1:]):                 # two defensive touches in a row = secured
        if side[ja] == "defence" and side[jb] == "defence":
            t_secure = min(t_secure, (kb - k0) * DT)
            break
    t_end = min(cfg.t_max_s, t_secure, t_inter, t_clear_far, (T - 1 - k0) * DT if T - 1 - k0 > 0 else cfg.t_max_s)
    window_s = (T - 1 - k0) * DT
    t_c = tc * DT
    if np.isfinite(t_secure) and t_secure <= cfg.t_max_s:
        secure_term = float(np.exp(-max(t_secure - t_c, 0) / cfg.secure_tau_s))
    elif np.isfinite(t_clear_far):
        secure_term = cfg.cleared_credit * float(np.exp(-max(t_clear_far - t_c, 0) / cfg.secure_tau_s))
    elif window_s >= cfg.t_max_s or np.isfinite(t_inter):
        secure_term = 0.0
    else:
        secure_term = np.nan                                         # window too short to know

    # defensive touches (first contact if defensive + chain) -> clearance value
    def_touches = ([(kc, crow)] if W == 1 and crow >= 0 else []) + \
                  [(k, j) for k, j in chain if side[j] == "defence" and (k - k0) * DT <= t_end + 1e-9]
    look = int(cfg.clear_look_s * FPS)
    clear_vals, clear_by = [], []
    for k, j in def_touches:
        if k + look <= T - 1:
            b0, b1 = ctx.B[k], ctx.B[k + look]
            v0 = location_value(b0[0], b0[1], header=b0[2] >= rc.header_min_z)
            v1 = location_value(b1[0], b1[1], header=b1[2] >= rc.header_min_z)
            clear_vals.append(float(v0 - v1)); clear_by.append(j)
    clear_value = float(np.mean(clear_vals)) if clear_vals else np.nan

    second = next(((k, j) for k, j in chain if j != crow), None) if np.isfinite(W) else None
    second_ball = (1.0 if side[second[1]] == "defence" else 0.0) if second else np.nan

    stepup = np.nan
    t_ref = t_secure if np.isfinite(t_secure) else t_clear_far
    if np.isfinite(t_ref):
        ka = k0 + int(round(t_ref * FPS)); kb = ka + int(cfg.stepup_s * FPS)
        line = ctx.def_idx[~gk_mask & (ctx.family != "counter")]
        if kb <= T - 1 and len(line):
            stepup = float(np.nanmean(ctx.P[kb, line, 0]) - np.nanmean(ctx.P[ka, line, 0]))

    # ------------------------------------------------------------------ D: shots and danger
    shots = e[(e.role == "att") & (e.event_type == "player_possession") & (e.end_type == "shot")
              & (e.t_s <= t_end + 1e-9)] if len(e) else e
    shot_rows, shot_resp = [], []
    for _, s in shots.iterrows():
        sd, sy = float(s.d_end), float(s.y_end_c)
        head = bool(s.is_header) if pd.notna(s.is_header) else False
        xg_np = float(xg_fn(sd, sy, head))
        ks = k0 + int(round(s.t_s * FPS))
        srow = np.flatnonzero(pid == int(s.player_id)) if pd.notna(s.player_id) else []
        dnear, nearest = np.nan, -1
        if len(srow) and ks <= T - 1:
            dd = np.hypot(ctx.P[ks, out_def, 0] - ctx.P[ks, srow[0], 0], ctx.P[ks, out_def, 1] - ctx.P[ks, srow[0], 1])
            if np.isfinite(dd).any():
                dnear, nearest = float(np.nanmin(dd)), int(out_def[np.nanargmin(dd)])
        xg = xg_np * (1 - cfg.shot_pressure_max * np.exp(-dnear / cfg.shot_pressure_scale_m)) if np.isfinite(dnear) else xg_np
        marker = -1
        if len(srow):
            mb = int(roles.marked_by_id.iloc[srow[0]]) if "marked_by_id" in roles else -1
            marker = int(np.flatnonzero(pid == mb)[0]) if mb >= 0 and (pid == mb).any() else -1
        shot_rows.append(dict(t_s=float(s.t_s), d=sd, y=sy, header=head, xg_np=xg_np, xg=xg, d_nearest=dnear,
                              shooter=s.player_name))
        shot_resp.append((marker, nearest, xg, xg_np - xg))
    xg_list = np.array([r["xg"] for r in shot_rows]) if shot_rows else np.zeros(0)
    G = float(1 - np.prod(1 - xg_list)) if len(xg_list) else 0.0
    pressure_credit = float(sum(r["xg_np"] - r["xg"] for r in shot_rows))

    theta = 0.0                                                      # danger reached without a shot
    k_end = min(k0 + int(round(t_end * FPS)), T - 1)
    for k in range(kc, k_end + 1):
        b = w.ball[k]
        if not np.isfinite(b[:2]).all() or (np.isfinite(b[2]) and b[2] > cfg.touch_max_z):
            continue
        dist = np.hypot(ctx.P[k, :, 0] - b[0], ctx.P[k, :, 1] - b[1])
        dist = np.where(np.isfinite(dist), dist, np.inf)
        j = int(dist.argmin())
        if dist[j] <= cfg.touch_radius and side[j] == "attack" and not is_taker[j]:
            theta = max(theta, float(location_value(b[0], b[1], header=b[2] >= rc.header_min_z)))
    if len(e):
        ap = e[(e.role == "att") & (e.event_type == "player_possession") & (e.t_s <= t_end + 1e-9)
               & (e.t_s > 0.3)]
        if len(ap):
            theta = max(theta, float(location_value(ap.d_start.to_numpy(), ap.y_start_c.to_numpy()).max()))
    shot = len(shot_rows) > 0
    goal = bool(shots.lead_to_goal.fillna(False).astype(bool).any()) if len(shots) else False

    # ------------------------------------------------------------------ ghost counterfactual input (EC-lite)
    S = roll.G.shape[0] - 1
    kg = min(k0 + S * (ctx.H // max(S, 1)), T - 1)
    att_box = [a for a in att_rows if np.isfinite(ctx.P[kg, a]).all()
               and ctx.P[kg, a, 0] <= rc.box_depth and abs(ctx.P[kg, a, 1]) <= rc.box_half_width]
    in_scope = np.flatnonzero((role_w > 0) & np.isfinite(roll.G[S]).all(1) & np.isfinite(roll.A[S]).all(1))
    shap_input = dict(att=ctx.P[kg, att_box] if att_box else np.zeros((0, 2)), actual=roll.A[S].copy(),
                      ghost=roll.G[S].copy(), ball=ctx.B[kg, :2].copy(), in_scope=in_scope)
    shap_input["actual"] = np.where(np.isfinite(shap_input["actual"]), shap_input["actual"], 1e3)
    shap_input["exposure_actual"] = float(_exposure_open(shap_input["att"], shap_input["actual"], shap_input["ball"], scfg))

    # ------------------------------------------------------------------ per-defender rows
    prow = []
    for i, j in enumerate(ctx.def_idx):
        d_ind, n_resp = 0.0, 0                                     # contest credit is added in _players (needs p_hat)
        for marker, nearest, xg, pc in shot_resp:
            if marker == j and nearest == j:
                d_ind -= xg; n_resp += 1
            elif marker == j:
                d_ind -= cfg.marker_share * xg; n_resp += 1
            elif nearest == j:
                d_ind -= (1 - cfg.marker_share if marker >= 0 else 1.0) * xg; n_resp += 1
            if nearest == j:
                d_ind += cfg.gamma_pressure * pc
        r_vals = [v for v, b in zip(clear_vals, clear_by) if b == j]
        sb = 1.0 if (second and second[1] == j and side[j] == "defence") else np.nan
        prow.append(dict(match_id=ctx.match_id, phase_index=w.phase_index, player_id=int(pid[j]),
                         player_name=roles.player_name.iloc[j] if "player_name" in roles else None,
                         setup_role=ctx.setup_role[i], family=ctx.family[i], role_weight=role_w[i],
                         threat_weight=threat[i], ghost_z=gz[i], mean_dev_m=dtab.mean_dev_m.iloc[i],
                         contest_responsible=bool(j == resp_c), won_first_contact=bool(W == 1 and j == crow),
                         clearance_value=float(np.sum(r_vals)) if r_vals else np.nan, n_clearances=len(r_vals),
                         won_second_ball=sb, shot_danger=d_ind if (n_resp or d_ind) else np.nan,
                         _row=i))
    players = pd.DataFrame(prow)

    m = w.meta
    row = dict(match_id=ctx.match_id, phase_index=w.phase_index, period=m.get("period"), time_start=m.get("time_start"),
               defending_team=m.get("def_team_name"), attacking_team=m.get("atk_team_name"),
               defending_team_id=m.get("def_team_id"), attacking_team_id=m.get("atk_team_id"), corner=w.corner,
               delivery_type=m.get("delivery_type"), def_scheme=m.get("def_scheme"), taker=m.get("taker_name"),
               window_s=window_s, t_contact_s=t_c, t_end_s=t_end,
               # O
               ghost_wz=ghost_wz, exposure_kick=exposure_kick, unmarked_threat=unmarked,
               n_atk_box=m.get("n_atk_in_box"), n_def_box=m.get("n_def_in_box"),
               # C
               contact_side=cside, contact_source=c_source, W=W, contact_d=c_d, contact_y=c_y, contact_header=c_header, contact_value=c_val,
               arrival_adv_s=adv_c, contact_pressure=press, contact_player=m.get("contact_player"),
               # D
               n_shots=len(shot_rows), shot=shot, goal=goal, xg_seq=G, xg_sum=float(xg_list.sum()),
               pressure_credit=pressure_credit, danger_no_shot=theta,
               # R
               secure_term=secure_term, t_secure_s=t_secure if np.isfinite(t_secure) else np.nan,
               cleared_far=np.isfinite(t_clear_far), clearance_value=clear_value, second_ball=second_ball,
               stepup_m=stepup,
               # ghost-time exposure (EC-lite)
               exposure_ghost_time=shap_input["exposure_actual"],
               # existing pipeline outcome flags, for validation
               ev_lead_to_shot=float(bool(m.get("ev_lead_to_shot"))), ev_lead_to_goal=float(bool(m.get("ev_lead_to_goal"))),
               ev_max_xthreat=cg._num(m.get("ev_max_xthreat")))
    return CornerRaw(key=ctx.key, row=row, players=players, shap_input=dict(shap_input, shots=shot_rows))


# =====================================================================================================
# 4. small cross-fitted models
# =====================================================================================================
class _Logit:
    """Standardised L2 logistic regression with a constant fallback when a fold has one class."""

    def __init__(self, C):
        self.C = C

    def fit(self, X, y):
        from sklearn.linear_model import LogisticRegression
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        self.const = float(y.mean()) if len(y) else 0.5
        self.m = None
        if len(np.unique(y)) == 2:
            self.m = LogisticRegression(C=self.C, max_iter=2000).fit((X - self.mu) / self.sd, y)
        return self

    def predict(self, X):
        X = np.atleast_2d(np.asarray(X, float))
        if self.m is None:
            return np.full(len(X), self.const)
        return self.m.predict_proba((X - self.mu) / self.sd)[:, 1]


def crossfit(X, y, groups, cfg: CDSCfg, fit_mask=None):
    """Match-grouped cross-fitting.  Returns (out-of-fold predictions for every row with finite X, list of the model
    that predicted each row, model fitted on all rows)."""
    X, y, groups = np.asarray(X, float), np.asarray(y, float), np.asarray(groups)
    okx = np.isfinite(X).all(1)
    fit_ok = okx & np.isfinite(y) & (np.ones(len(y), bool) if fit_mask is None else np.asarray(fit_mask, bool))
    pred, row_model = np.full(len(y), np.nan), [None] * len(y)
    full = _Logit(cfg.logit_C).fit(X[fit_ok], y[fit_ok])
    for held in cg.group_folds(groups, cfg.n_splits, cfg.seed):
        m = _Logit(cfg.logit_C).fit(X[fit_ok & ~held], y[fit_ok & ~held])
        rows = np.flatnonzero(held & okx)
        if len(rows):
            pred[rows] = m.predict(X[rows])
        for r in rows:
            row_model[r] = m
    return pred, row_model, full


def shapley_exposure(si: dict, scfg: cg.ScoreCfg):
    """Exact Shapley split of exposure(actual) - exposure(all in-scope defenders at their ghost position).
    Returns (phi per defender row, exposure_ghost, sum of single-player substitution effects)."""
    S_ = si["in_scope"]
    m = len(si["actual"])
    phi = np.zeros(m)
    if len(S_) == 0 or len(si["att"]) == 0:
        return phi, si["exposure_actual"], 0.0
    n = len(S_)
    masks = np.array(list(itertools.product([0, 1], repeat=n)), bool)         # (2^n, n): True = moved to ghost
    pos = np.repeat(si["actual"][None], len(masks), 0)
    pos[:, S_] = np.where(masks[..., None], si["ghost"][S_][None], si["actual"][S_][None])
    val = _exposure_open(si["att"], pos, si["ball"], scfg)                  # (2^n,)
    idx = {tuple(mk): v for mk, v in zip(map(tuple, masks), val)}
    from math import factorial
    for q in range(n):
        tot = 0.0
        for mk, v in idx.items():
            if mk[q]:
                continue
            with_q = list(mk); with_q[q] = True
            s = sum(mk)
            wgt = factorial(s) * factorial(n - s - 1) / factorial(n)
            tot += wgt * (v - idx[tuple(with_q)])                   # exposure removed by moving q to his ghost
        phi[S_[q]] = tot                                            # > 0: q's real position created exposure
    ghost_all = float(val[-1])
    singles = sum(float(val[0] - idx[tuple(np.eye(n, dtype=bool)[q])]) for q in range(n))
    return phi, ghost_all, singles


# =====================================================================================================
# 5. the scorer
# =====================================================================================================
class CornerDefenceScorer:
    """Usage
    -----
        scorer_all = cg.Scorer(best_cfg).fit(ctxs)              # ghost scorer (out-of-fold roll-outs)
        events     = load_events({c.match_id for c in ctxs}, DATA_ROOT)
        cds = CornerDefenceScorer().fit([c for c in ctxs if c.ok], scorer_all.oof, scorer_all.dev_stats, events)
        cds.table, cds.players                                   # every reference corner, scored out-of-fold
        card = cds.score_one(ctx, rollout, events)               # one (new) corner, scored with the full models
        cds.plot_card(card)

    fit() also builds the reference distribution: z-scores and the 0-100 scale are relative to these corners."""

    def __init__(self, cfg: CDSCfg = CDSCfg(), scfg: cg.ScoreCfg = cg.ScoreCfg(), xg_fn=None):
        self.cfg, self.scfg = cfg, scfg
        self.xg_fn = xg_fn or xg_geometric

    # ------------------------------------------------------------------ fitting
    def fit(self, ctxs, rollouts, dev_stats, events: dict):
        ctxs = [c for c in ctxs if c.ok]
        if len(rollouts) != len(ctxs):
            raise ValueError("rollouts must be aligned with the QC-ok contexts (e.g. Scorer(...).fit(ctxs).oof)")
        self.dev_stats = dev_stats
        pts = []
        for c in ctxs:
            kc = c.k0 + int(np.clip(c.w.tc_rel, 0, len(c.w.t_rel) - 1 - c.k0))
            pts.append(c.B[kc, :2])
        self.prior = DeliveryPrior(self.cfg).fit(pts)
        raws = [corner_raw(c, r, dev_stats, events.get(c.match_id), self.prior, self.cfg, self.scfg, self.xg_fn)
                for c, r in zip(ctxs, rollouts)]
        self.ctxs, self.rollouts = ctxs, rollouts
        self._raws = {r.key: r for r in raws}
        tab = pd.DataFrame([r.row for r in raws])
        groups = tab.match_id.to_numpy()
        cfg = self.cfg

        # first-contact expectation p_hat (given where the ball went and the race to that point from the kick state)
        self.fc_cols = ["contact_d", "contact_y", "arrival_adv_s", "contact_value"]
        tab["p_hat"], _, self.m_fc = crossfit(tab[self.fc_cols], tab.W, groups, cfg)
        # EC-lite: P(shot) at the kick, at first contact, and at the ghost time (exposure only)
        y = tab.shot.astype(float).to_numpy()
        self.k_cols = ["exposure_kick", "unmarked_threat", "ghost_wz"]
        self.c_cols = self.k_cols + ["contact_value", "arrival_adv_s", "W"]
        tab["EC_0"] = float(y.mean())
        tab["EC_k"], _, self.m_k = crossfit(self._fill(tab, self.k_cols, fit=True), y, groups, cfg)
        Xc = self._fill(tab, self.c_cols, fit=True)
        tab["EC_c"], self._row_mc, self.m_c = crossfit(Xc, y, groups, cfg)
        tab["_W_cf"] = self._contest_cf(tab, Xc, self._row_mc)
        tab["EC_g"], self._row_mg, self.m_g = crossfit(tab[["exposure_ghost_time"]], y, groups, cfg)
        tab = self._ghost_ec(tab, self._row_mg)

        # standardisation constants for every sub-term and component, from these (out-of-fold) corners
        tab = self._components(tab, fit=True)
        players = self._players(tab, fit=True)
        self.table, self.players = tab, players
        return self

    def _fill(self, tab, cols, fit=False):
        X = tab[cols].astype(float).copy()
        if fit:
            self._med = {**getattr(self, "_med", {}), **X.median().to_dict()}
        if "W" in cols:                                      # unknown first-contact winner -> its expectation
            X["W"] = X["W"].fillna(tab["p_hat"])
        return X.fillna(self._med).to_numpy()

    def _contest_cf(self, tab, Xc, row_models):
        """EC at first contact if the contest had gone to expectation: p*EC(W=1) + (1-p)*EC(W=0)."""
        wi = self.c_cols.index("W")
        out = np.full(len(tab), np.nan)
        for i in range(len(tab)):
            m = row_models[i] if row_models is not None else self.m_c
            if m is None:
                continue
            if not np.isfinite(tab.W.iloc[i]):                    # winner unknown -> no contest step in the chain
                out[i] = m.predict(Xc[i])[0]
                continue
            x1, x0 = Xc[i].copy(), Xc[i].copy()
            x1[wi], x0[wi] = 1.0, 0.0
            p = tab.p_hat.iloc[i] if np.isfinite(tab.p_hat.iloc[i]) else Xc[i, wi]
            out[i] = p * m.predict(x1)[0] + (1 - p) * m.predict(x0)[0]
        return out

    def _ghost_ec(self, tab, row_models):
        ec_g, sys_, phis = [], [], {}
        for i, key in enumerate(zip(tab.match_id, tab.phase_index)):
            si = self._raws[key].shap_input
            m = row_models[i] if row_models is not None else self.m_g
            phi, e_ghost, singles = shapley_exposure(si, self.scfg)
            e_act = si["exposure_actual"]
            ec_act, ec_gh = m.predict([[e_act]])[0], m.predict([[e_ghost]])[0]
            slope = (ec_act - ec_gh) / (e_act - e_ghost) if abs(e_act - e_ghost) > 1e-9 else 0.0
            phis[key] = phi * slope                                    # Shapley in P(shot) units (linearised)
            ec_g.append(ec_gh)
            sys_.append((ec_act - ec_gh) - singles * slope)
        tab["EC_ghost"] = ec_g
        tab["ghost_move_cost"] = tab.EC_g - tab.EC_ghost                 # > 0: real movement raised P(shot)
        tab["ghost_system_cost"] = sys_                                  # coordination part (not any one player)
        self._phis = phis
        return tab

    # ------------------------------------------------------------------ components
    def _z(self, tab, col, fit, sign=1.0):
        if fit:
            v = tab[col].astype(float)
            self._stats[col] = (float(v.mean()), float(max(v.std(ddof=0), 1e-6)))
        mu, sd = self._stats[col]
        return sign * (tab[col].astype(float) - mu) / sd

    def _components(self, tab, fit=False):
        cfg = self.cfg
        if fit:
            self._stats = {}
        t = tab.copy()
        # O  (all sub-terms are "bad" quantities -> sign -1)
        zO = np.column_stack([self._z(t, "ghost_wz", fit, -1), self._z(t, "exposure_kick", fit, -1),
                              self._z(t, "unmarked_threat", fit, -1)])
        t["O_raw"] = [_wmean(r, [cfg.lam_ghost, cfg.lam_exposure, cfg.lam_unmarked]) for r in zO]
        # C  = (W - p_hat) + eta * (1 - W) * (pressure - mean pressure at lost contacts)
        if fit:
            self._pbar = float(t.loc[t.W == 0, "contact_pressure"].mean()) if (t.W == 0).any() else 0.0
        pr = (t.contact_pressure - self._pbar).fillna(0.0)
        t["C_raw"] = (t.W - t.p_hat) + cfg.eta_pressure * (1 - t.W) * pr
        # D  = -(G + nu * theta * 1[no shot]) + gamma * pressure credit
        t["D_raw"] = -(t.xg_seq + cfg.nu_noshot * t.danger_no_shot * (~t.shot.astype(bool))) \
            + cfg.gamma_pressure * t.pressure_credit
        # R  = weighted mean of available standardised sub-terms
        zR = np.column_stack([self._z(t, "secure_term", fit), self._z(t, "clearance_value", fit),
                              self._z(t, "second_ball", fit), self._z(t, "stepup_m", fit)])
        t["R_raw"] = [_wmean(r, cfg.rho) for r in zR]
        for k in COMPONENTS:
            t[k] = self._z(t, f"{k}_raw", fit)
        wts = dict(O=cfg.w_O, C=cfg.w_C, D=cfg.w_D, R=cfg.w_R)
        comp = t[list(COMPONENTS)].to_numpy(float)
        t["CDS"] = [_wmean(r, [wts[k] for k in COMPONENTS]) for r in comp]
        t["CDS_process"] = [_wmean(r[:2], [cfg.w_O, cfg.w_C]) for r in comp]
        t["CDS_outcome"] = [_wmean(r[2:], [cfg.w_D, cfg.w_R]) for r in comp]
        if fit:
            self._cds_sd = float(max(t.CDS.std(ddof=0), 1e-6))
            ok = t[["O", "C", "D"]].notna().all(1)
            X = np.column_stack([np.ones(ok.sum()), t.loc[ok, "O"], t.loc[ok, "C"]])
            self._luck_beta = np.linalg.lstsq(X, t.loc[ok, "D"].to_numpy(), rcond=None)[0]
        t["CDS_100"] = 100 * norm.cdf(t.CDS / self._cds_sd)
        b = self._luck_beta
        t["luck"] = t.D - (b[0] + b[1] * t.O.fillna(0) + b[2] * t.C.fillna(0))
        p, o = t.CDS_process, t.CDS_outcome
        t["quadrant"] = np.select([(p >= 0) & (o >= 0), (p >= 0) & (o < 0), (p < 0) & (o >= 0), (p < 0) & (o < 0)],
                                  ["controlled", "unlucky", "survived (warning)", "deserved failure"], default="n/a")
        # EC-lite chain (P(shot) units; positive = more danger)
        t["dEC_org"] = t.EC_k - t.EC_0
        t["dEC_delivery"] = t._W_cf - t.EC_k
        t["dEC_contest"] = t.EC_c - t._W_cf
        t["dEC_post"] = t.shot.astype(float) - t.EC_c
        t["DEC_shots_prevented"] = -(t.dEC_org + t.dEC_contest + t.dEC_post)
        return t

    # ------------------------------------------------------------------ players
    def _players(self, tab, fit=False):
        cfg, rows = self.cfg, []
        for key, raw in ((k, self._raws[k]) for k in zip(tab.match_id, tab.phase_index)):
            r = tab[(tab.match_id == key[0]) & (tab.phase_index == key[1])].iloc[0]
            p = raw.players.copy()
            p["o"] = -p.ghost_z
            c = np.full(len(p), np.nan)
            if np.isfinite(r.W):
                resp = p.contest_responsible.to_numpy(bool)
                pr = r.contact_pressure - self._pbar if np.isfinite(r.contact_pressure) else 0.0
                c[resp] = (r.W - r.p_hat) + cfg.eta_pressure * (1 - r.W) * pr
            p["c"] = c
            p["r"] = p[["clearance_value"]].sum(1, min_count=1) + \
                (p.won_second_ball - self._stats["second_ball"][0]).fillna(0) * 0.1
            p.loc[p.clearance_value.isna() & p.won_second_ball.isna(), "r"] = np.nan
            p["d"] = p.shot_danger
            phi = self._phis.get(key)
            p["ghost_ec_cost"] = phi[p._row.to_numpy()] if phi is not None else np.nan
            p["defending_team"], p["attacking_team"] = r.defending_team, r.attacking_team
            rows.append(p.drop(columns="_row"))
        P = pd.DataFrame(rows[0].iloc[0:0]) if not rows else pd.concat(rows, ignore_index=True)
        if fit:
            self._pstats = {}
        wts = dict(o=cfg.w_O, c=cfg.w_C, d=cfg.w_D, r=cfg.w_R)
        for k in wts:
            v = P[k].astype(float)
            if fit:
                self._pstats[k] = (float(v.mean()) if v.notna().any() else 0.0,
                                   float(max(v.std(ddof=0), 1e-6)) if v.notna().sum() > 1 else 1.0)
            mu, sd = self._pstats[k]
            P[f"{k}_z"] = (v - mu) / sd
        P["CDS_player"] = [_wmean(r, list(wts.values())) for r in P[[f"{k}_z" for k in wts]].to_numpy(float)]
        P.loc[P.role_weight <= 0, "CDS_player"] = np.nan                 # counter / rest-defence players are not scored
        return P

    # ------------------------------------------------------------------ scoring new corners with the full models
    def score(self, ctxs, rollouts, events: dict):
        """Score corners NOT in the reference set (e.g. a new match) with the models fitted on all reference corners."""
        ctxs = [c for c in ctxs if c.ok]
        raws = [corner_raw(c, r, self.dev_stats, events.get(c.match_id), self.prior, self.cfg, self.scfg, self.xg_fn)
                for c, r in zip(ctxs, rollouts)]
        saved = self._raws
        self._raws = {**saved, **{r.key: r for r in raws}}
        tab = pd.DataFrame([r.row for r in raws])
        tab["p_hat"] = self.m_fc.predict(tab[self.fc_cols].astype(float).fillna(self._med).to_numpy())
        tab.loc[~np.isfinite(tab[self.fc_cols].astype(float)).all(1), "p_hat"] = np.nan
        tab["EC_0"] = float(self.table.EC_0.iloc[0])
        tab["EC_k"] = self.m_k.predict(self._fill(tab, self.k_cols))
        Xc = self._fill(tab, self.c_cols)
        tab["EC_c"] = self.m_c.predict(Xc)
        tab["_W_cf"] = self._contest_cf(tab, Xc, None)
        tab["EC_g"] = self.m_g.predict(tab[["exposure_ghost_time"]].to_numpy(float))
        tab = self._ghost_ec(tab, None)
        tab = self._components(tab)
        players = self._players(tab)
        return tab, players

    def score_one(self, ctx, rollout, events: dict) -> dict:
        """One corner -> card dict(row=Series, players=DataFrame, ctx, rollout).  If the corner is in the reference set
        its out-of-fold score is returned (so it is never graded by a model that saw its match)."""
        if ctx.key in self._raws and ((self.table.match_id == ctx.match_id) & (self.table.phase_index == ctx.w.phase_index)).any():
            row = self.table[(self.table.match_id == ctx.match_id) & (self.table.phase_index == ctx.w.phase_index)].iloc[0]
            pl = self.players[(self.players.match_id == ctx.match_id) & (self.players.phase_index == ctx.w.phase_index)]
        else:
            t, p = self.score([ctx], [rollout], events)
            row, pl = t.iloc[0], p
        return dict(row=row, players=pl.reset_index(drop=True), ctx=ctx, rollout=rollout)

    # ------------------------------------------------------------------ reports
    def team_report(self, tab: pd.DataFrame | None = None) -> pd.DataFrame:
        """Opponent-adjusted team CDS: ridge model CDS = mu + u_defending + v_attacking, ridge strength = residual
        variance / between-team variance (empirical Bayes).  `CDS_adj` is u, with an approximate 95% interval."""
        t = (self.table if tab is None else tab).dropna(subset=["CDS"])
        dteams, ateams = sorted(t.defending_team.dropna().unique()), sorted(t.attacking_team.dropna().unique())
        X = np.zeros((len(t), len(dteams) + len(ateams)))
        di = t.defending_team.map({k: i for i, k in enumerate(dteams)}).to_numpy()
        ai = t.attacking_team.map({k: i for i, k in enumerate(ateams)}).to_numpy()
        X[np.arange(len(t)), di] = 1
        X[np.arange(len(t)), len(dteams) + ai] = 1
        y = t.CDS.to_numpy() - t.CDS.mean()
        g = t.groupby("defending_team").CDS
        within = float(g.var(ddof=1).mean()) if len(g) > 1 else float(y.var())
        between = max(float(g.mean().var(ddof=1)) - within / float(g.size().mean()), 0.02 * within)
        lam = within / between
        beta = np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ y)
        n = g.size()
        out = pd.DataFrame(dict(
            corners=n, matches=t.groupby("defending_team").match_id.nunique(),
            CDS_raw=g.mean(), CDS_adj=pd.Series(beta[:len(dteams)], dteams),
            O=t.groupby("defending_team").O.mean(), C=t.groupby("defending_team").C.mean(),
            D=t.groupby("defending_team").D.mean(), R=t.groupby("defending_team").R.mean(),
            shot_rate=t.groupby("defending_team").shot.mean(), xg_per_corner=t.groupby("defending_team").xg_seq.mean(),
            survived_warnings=t.groupby("defending_team").quadrant.apply(lambda s: int((s == "survived (warning)").sum())),
            opponent_strength=pd.Series(beta[len(dteams):], ateams).reindex(dteams)))
        se = np.sqrt(within / (n + lam))
        out["CDS_adj_lo"], out["CDS_adj_hi"] = out.CDS_adj - 1.96 * se, out.CDS_adj + 1.96 * se
        out["shrinkage_lambda"] = lam
        return out.sort_values("CDS_adj", ascending=False)

    def player_report(self, players: pd.DataFrame | None = None, min_corners: int = 3) -> pd.DataFrame:
        """Season view per defender, shrunk towards 0 (= average) with k = within / between variance."""
        p = (self.players if players is None else players).dropna(subset=["CDS_player"])
        g = p.groupby(["player_id", "player_name", "defending_team"])
        agg = g.agg(corners=("CDS_player", "size"), CDS_mean=("CDS_player", "mean"), o=("o_z", "mean"),
                    c=("c_z", "mean"), d=("d_z", "mean"), r=("r_z", "mean"),
                    contests=("c", lambda s: int(s.notna().sum())), ghost_ec_cost=("ghost_ec_cost", "sum"),
                    main_role=("setup_role", lambda s: s.mode().iat[0])).reset_index()
        within = float(p.groupby("player_id").CDS_player.var(ddof=1).mean())
        between = max(float(agg.CDS_mean.var(ddof=1)) - within / float(agg.corners.mean()), 0.02 * within)
        k = within / between
        agg["CDS_shrunk"] = agg.corners * agg.CDS_mean / (agg.corners + k)
        agg["shrink_k"] = k
        return agg[agg.corners >= min_corners].sort_values("CDS_shrunk", ascending=False)

    def validity(self, tab: pd.DataFrame | None = None, n_boot: int = 2000) -> pd.DataFrame:
        """Do better (higher) process scores go with fewer shots / less xG?  AUC uses -score so 0.5 = no signal and
        > 0.5 = valid direction; cluster bootstrap over matches.  Only O, C and CDS_process are honest tests (D and the
        full CDS contain the outcome)."""
        t = self.table if tab is None else tab
        rows = []
        for c in ["O", "C", "R", "CDS_process", "CDS", "D"]:
            a = cg.auc_with_ci(t.shot.astype(float), -t[c], t.match_id, n_boot)
            x = t[["xg_seq", c]].dropna()
            rows.append(dict(score=c, auc_shot=a["auc"], ci_lo=a["lo"], ci_hi=a["hi"], n=a["n"], shots=a["positives"],
                             spearman_vs_xg=spearmanr(x.xg_seq, x[c])[0] if len(x) > 5 else np.nan,
                             outcome_free=c in ("O", "C", "CDS_process")))
        return pd.DataFrame(rows).set_index("score")

    def reliability(self, tab: pd.DataFrame | None = None, n_rep: int = 200, seed: int = 0) -> pd.DataFrame:
        """Random split-half reliability of TEAM means per component (Spearman-Brown corrected), and the corners per
        team that would be needed for reliability 0.7.  With ~10 corners a team expect very wide values."""
        t = self.table if tab is None else tab
        rng, rows = np.random.default_rng(seed), []
        for c in list(COMPONENTS) + ["CDS_process", "CDS_outcome", "CDS"]:
            rs = []
            for _ in range(n_rep):
                half = rng.random(len(t)) < 0.5
                a = t[half].groupby("defending_team")[c].mean()
                b = t[~half].groupby("defending_team")[c].mean()
                j = a.index.intersection(b.index)
                if len(j) > 3:
                    rs.append(np.corrcoef(a[j], b[j])[0, 1])
            r = float(np.nanmean(rs)) if rs else np.nan
            sb = 2 * r / (1 + r) if np.isfinite(r) and r > -1 else np.nan
            n_team = t.groupby("defending_team").size().mean()
            icc = sb / (n_team - (n_team - 1) * sb) if np.isfinite(sb) and sb > 0 else np.nan
            need = 0.7 * (1 - icc) / (0.3 * icc) if np.isfinite(icc) and icc > 0 else np.nan
            rows.append(dict(component=c, split_half_r=r, spearman_brown=sb, per_corner_icc=icc,
                             corners_for_rel_0_7=need))
        return pd.DataFrame(rows).set_index("component")

    # ------------------------------------------------------------------ plot
    def plot_card(self, card: dict, figsize=(15, 6)):
        """Left: the corner with real (solid) and ghost (dashed) defender paths, coloured by ghost z.
        Right: component scores and the EC-lite chain."""
        import matplotlib.pyplot as plt
        row, pl = card["row"], card["players"]
        fig, (ax0, ax1, ax2) = plt.subplots(1, 3, figsize=figsize, gridspec_kw=dict(width_ratios=[2.2, 1, 1.2]))
        dtab = pl.rename(columns={})[["match_id", "phase_index", "player_id", "ghost_z"]]
        cg.plot_ghost_corner(card["rollout"], ax0, None, dtab)
        ax0.set_title(f"{row.defending_team} defending vs {row.attacking_team}  |  match {row.match_id} phase "
                      f"{row.phase_index} {row.corner}\nCDS {row.CDS:+.2f}  ({row.CDS_100:.0f}/100)  ·  {row.quadrant}",
                      fontsize=9)
        vals = [row[k] for k in COMPONENTS] + [row.CDS_process, row.CDS_outcome, row.CDS]
        labs = ["Organisation", "Contest", "Danger supp.", "Recovery", "Process", "Outcome", "CDS"]
        cols = ["tab:green" if np.isfinite(v) and v >= 0 else "tab:red" for v in vals]
        ax1.barh(labs[::-1], np.nan_to_num(vals[::-1]), color=cols[::-1])
        for yv, v in enumerate(vals[::-1]):
            ax1.text(0, yv, " n/a" if not np.isfinite(v) else f" {v:+.2f}", va="center", fontsize=8)
        ax1.axvline(0, color="k", lw=.8); ax1.set_xlim(-3, 3); ax1.set_title("z-scores (higher = better)", fontsize=9)
        steps = [("EC_0 base", row.EC_0), ("org", row.dEC_org), ("delivery", row.dEC_delivery),
                 ("contest", row.dEC_contest), ("after contact", row.dEC_post)]
        level, xs, bottoms, heights = 0.0, [], [], []
        for i, (lab, v) in enumerate(steps):
            v = 0.0 if not np.isfinite(v) else v
            bottoms.append(0 if i == 0 else level); heights.append(v); level = v if i == 0 else level + v
        ax2.bar(range(len(steps)), heights, bottom=bottoms,
                color=["0.6"] + ["tab:red" if h > 0 else "tab:green" for h in heights[1:]])
        ax2.set_xticks(range(len(steps))); ax2.set_xticklabels([s[0] for s in steps], rotation=30, fontsize=8)
        ax2.axhline(float(row.shot), color="k", ls=":", lw=1)
        ax2.set_ylabel("P(shot in sequence)")
        ax2.set_title(f"EC-lite chain (shot={'yes' if row.shot else 'no'}, xG {row.xg_seq:.2f})\n"
                      f"ghost movement cost {row.ghost_move_cost:+.3f}, system part {row.ghost_system_cost:+.3f}",
                      fontsize=9)
        plt.tight_layout()
        return fig
