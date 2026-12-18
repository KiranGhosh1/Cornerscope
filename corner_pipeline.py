"""
corner_pipeline.py
==================
The corner pipeline from 01_corner_detection_and_roles.ipynb as a module, so it can be run on
every match.  The block between the BEGIN / END markers is machine-extracted from the notebook with `ast`
so the detector and role classifier behave as they do there.

Everything after END is new: per-match pitch size, a `process_match()` wrapper that runs the pipeline for one
match and condenses the result into compact per-corner `CornerWindow` objects (so 20 matches of ~90 MB tracking
never sit in memory together), on-disk caching and a coverage report.
"""
from __future__ import annotations

import json, time, warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

# ======================= BEGIN: from 01_corner_detection_and_roles.ipynb =======================

FPS = 10.0

@dataclass(frozen=True)
class Cfg:
    L: float = 105.0                 # pitch (m) — override from match metadata if available
    W: float = 68.0
    # tracking detector
    corner_tol: float = 4.0          # ball within this of a flag while placed
    still_speed: float = 2.0         # m/s (smoothed)
    min_still_s: float = 1.0
    merge_gap_s: float = 8.0
    kick_speed: float = 8.0          # m/s
    kick_window_s: float = 3.0
    leave_zone_m: float = 8.0
    out_lookback_s: float = 10.0
    taker_radius: float = 3.0
    box_depth: float = 16.5
    box_half_width: float = 20.16
    min_box_players: int = 5
    min_score: float = 0.6
    # linking to phases
    link_before_s: float = 10.0      # kick may precede phase start by this much
    # event-side corner rule
    zone_x: float = 48.0             # phase start counts as "corner zone" if |x| >= zone_x and |y| >= zone_y
    zone_y: float = 28.0

CFG = Cfg()

WEIGHTS = dict(out_before=1.0, inward=1.0, fast_kick=0.5, taker_near=1.0, box_crowd=1.0, lofted=0.5)

CORNER_NAMES = ["BL", "TL", "BR", "TR"]

EVENT_COLS = [
    "event_id", "phase_index", "frame_start", "frame_end", "period", "event_type", "event_subtype",
    "team_id", "team_shortname", "player_id", "player_name", "player_position",
    "game_interruption_before", "game_interruption_after", "start_type", "end_type",
    "x_start", "y_start", "x_end", "y_end", "penalty_area_start", "penalty_area_end",
    "lead_to_shot", "lead_to_goal", "pass_outcome", "targeted", "received", "high_pass", "is_header",
    "player_targeted_name", "player_targeted_position", "possession_danger", "xthreat",
    "xshot_player_possession_max", "possession_epv_delta_for", "overall_pressure_start",
    "n_passing_options", "organised_defense", "defensive_structure",
]

def to_raw(x, y, attacking_side):
    """Normalised (attack +x) -> raw pitch coordinates used by tracking."""
    s = np.where(np.asarray(attacking_side) == "left_to_right", 1.0, -1.0)
    return np.asarray(x) * s, np.asarray(y) * s

def event_corners(ph, ev, cfg=CFG):
    sp = ph[ph.team_in_possession_phase_type == "set_play"].copy()
    e = ev[ev.phase_index.isin(sp["index"])]

    flags = pd.DataFrame({
        "phase_index": e.phase_index,
        "has_corner_label": e.game_interruption_before.astype(str).str.startswith("corner")
                            | e.start_type.eq("corner_reception"),
        "other_setpiece": e.game_interruption_before.astype(str).str.contains("free_kick|throw_in|goal_kick")
                          | e.start_type.astype(str).str.contains("free_kick|throw_in|goal_kick"),
    }).groupby("phase_index")[["has_corner_label", "other_setpiece"]].any()
    sp = sp.join(flags, on="index")
    sp[["has_corner_label", "other_setpiece"]] = sp[["has_corner_label", "other_setpiece"]].fillna(False).astype(bool)

    in_zone = (sp.x_start.abs() >= cfg.zone_x) & (sp.y_start.abs() >= cfg.zone_y)
    sp["corner_evidence"] = np.select(
        [sp.has_corner_label, in_zone & ~sp.other_setpiece], ["labelled", "location_only"], default="")
    sp = sp[sp.corner_evidence != ""].copy()

    # raw-frame start position + the end of the pitch being attacked
    sp["raw_x_start"], sp["raw_y_start"] = to_raw(sp.x_start, sp.y_start, sp.attacking_side)
    sp["attacked_end_x"] = np.where(sp.attacking_side == "left_to_right", 1, -1) * cfg.L / 2
    return sp

def corner_phase_details(ph_row, ev):
    """One row summarising what the dynamic events say happened in a corner phase."""
    e = ev[ev.phase_index == ph_row["index"]]
    atk, dfn = e[e.team_id == ph_row.team_in_possession_id], e[e.team_id != ph_row.team_in_possession_id]
    pp = atk[atk.event_type == "player_possession"].sort_values("frame_start")
    rec = pp[pp.start_type == "corner_reception"]
    first = rec.iloc[0] if len(rec) else (pp.iloc[0] if len(pp) else None)
    shots = pp[pp.end_type == "shot"]
    po = atk[atk.event_type == "passing_option"]
    runs_ = atk[atk.event_type == "off_ball_run"]

    d = dict(
        phase_index=ph_row["index"], n_events=len(e),
        first_receiver=None if first is None else first.player_name,
        receiver_pos=None if first is None else first.player_position,
        receive_frame=None if first is None else int(first.frame_start),
        receive_x=np.nan if first is None else first.x_start, receive_y=np.nan if first is None else first.y_start,
        receive_in_box=False if first is None else bool(first.penalty_area_start),
        n_possessions=len(pp), possession_end_types=",".join(pp.end_type.dropna().astype(str).tolist()),
        shot_taken=len(shots) > 0, shooter=shots.player_name.iloc[0] if len(shots) else None,
        n_passing_options=len(po), n_targeted=int(po.targeted.fillna(False).astype(bool).sum()),
        max_xthreat=po.xthreat.max(), max_possession_danger=pp.possession_danger.astype(str).replace("nan", np.nan).dropna().mode().iloc[0]
                    if pp.possession_danger.notna().any() else None,
        max_xshot=pp.xshot_player_possession_max.max(),
        n_cross_receiver_runs=int((runs_.event_subtype == "cross_receiver").sum()), n_runs=len(runs_),
        n_defender_engagements=int((dfn.event_type == "on_ball_engagement").sum()),
        defenders_engaging=",".join(dfn[dfn.event_type == "on_ball_engagement"].player_name.dropna().unique()[:4]),
        lead_to_shot=bool(ph_row.team_possession_lead_to_shot), lead_to_goal=bool(ph_row.team_possession_lead_to_goal),
    )
    return d

@dataclass
class Tracking:
    frame: np.ndarray; period: np.ndarray; ts: np.ndarray
    ball: np.ndarray; detected: np.ndarray; P: np.ndarray; pid: np.ndarray
    def __len__(self): return len(self.frame)

def _parse(line):
    if line.startswith('"{'):                       # CSV-escaped JSON line
        line = line[1:-1].replace('""', '"')
    return json.loads(line)

def load_tracking(path):
    with open(path, encoding="utf-8") as f:
        recs = [_parse(s) for s in (l.strip() for l in f) if s]
    n, nz = len(recs), (lambda v: np.nan if v is None else v)
    ball = np.array([[nz(r["ball_data"]["x"]), nz(r["ball_data"]["y"]), nz(r["ball_data"]["z"])] for r in recs], float)
    det = np.array([nz(r["ball_data"]["is_detected"]) for r in recs], float)
    k = max(len(r["player_data"]) for r in recs)
    P, pid = np.full((n, k, 2), np.nan), np.full((n, k), -1, int)
    for i, r in enumerate(recs):
        for j, p in enumerate(r["player_data"]):
            P[i, j] = (nz(p["x"]), nz(p["y"])); pid[i, j] = p["player_id"]
    return Tracking(np.array([r["frame"] for r in recs]), np.array([nz(r["period"]) for r in recs], float),
                    np.array([r["timestamp"] or "" for r in recs]), ball, det, P, pid)

def runs(mask):
    d = np.diff(np.r_[False, mask, False].astype(np.int8))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1))

def ball_speed(xy):
    """m/s between consecutive tracked frames; NaN across gaps (no fake spikes)."""
    return np.hypot(*np.diff(xy, axis=0, prepend=np.nan).T) * FPS

def _exit_vector(xy, kick, win=10):
    seg = xy[kick: kick + win + 1]; ok = ~np.isnan(seg[:, 0])
    if ok.sum() < 2 or np.isnan(xy[kick - 1, 0]):
        return None
    return seg[ok][-1] - xy[kick - 1]

def detect_corners(trk, cfg=CFG, player_team=None, return_rejected=False):
    """Vectorised corner detector. player_team: Series player_id -> team_id (optional, enables team features)."""
    xy, z = trk.ball[:, :2], trk.ball[:, 2]
    n, hx, hy = len(xy), cfg.L / 2, cfg.W / 2
    flags = np.array([(sx * hx, sy * hy) for sx in (-1, 1) for sy in (-1, 1)])           # BL, TL, BR, TR
    d_flag = np.linalg.norm(xy[None] - flags[:, None], axis=2)
    d_safe = np.where(np.isnan(d_flag), np.inf, d_flag)
    nearest, d_min = d_safe.argmin(0), d_safe.min(0)
    speed = ball_speed(xy)
    speed_s = pd.Series(speed).rolling(5, center=True, min_periods=3).median().to_numpy()

    # Path A: stationary placements (merge re-placements at the same flag)
    still = (d_min < cfg.corner_tol) & (speed_s < cfg.still_speed)
    events = []
    for a, b in runs(still):
        k = int(nearest[(a + b) // 2])
        if events and events[-1][2] == k and a - events[-1][1] <= cfg.merge_gap_s * FPS:
            events[-1] = (events[-1][0], b, k, False)
        else:
            events.append((a, b, k, False))
    events = [e for e in events if e[1] - e[0] + 1 >= int(cfg.min_still_s * FPS)]

    # Path B: tracking resumes at a flag with the ball already accelerating away
    covered = np.zeros(n, bool)
    for a, b, *_ in events:
        covered[max(0, a - 50): b + 50] = True
    for _, g_end in runs(np.isnan(xy[:, 0])):
        f = g_end + 1
        if f < n - 15 and not covered[f] and d_min[f] < cfg.corner_tol and np.nan_to_num(speed[f:f + 15]).max() >= cfg.kick_speed:
            events.append((f, f, int(nearest[f]), True))
    events.sort()

    found, rejected = [], []
    for a, b, k, gap_entry in events:
        cx, cy = flags[k]
        k0 = b if gap_entry else b + 1
        fast = np.flatnonzero(np.nan_to_num(speed[k0: k0 + int(cfg.kick_window_s * FPS)]) >= cfg.kick_speed)
        base = dict(start=a, end=b, corner=CORNER_NAMES[k], period=trk.period[a])
        if fast.size == 0:
            rejected.append(dict(base, kick=b, timestamp=trk.ts[b], reason="no kick (speed)")); continue
        kick = k0 + int(fast[0])
        d_after = d_flag[k, kick: kick + 2 * int(FPS) + 1]
        if not (np.isnan(d_after).any() or d_after.max() >= cfg.leave_zone_m):
            rejected.append(dict(base, kick=kick, timestamp=trk.ts[kick], reason="ball stayed in corner zone")); continue

        f = {}
        pre = slice(max(0, a - int(cfg.out_lookback_s * FPS)), a)
        outside = (np.abs(xy[pre, 0]) > hx + .3) | (np.abs(xy[pre, 1]) > hy + .3)
        f["out_before"] = float((np.isnan(xy[pre, 0]) | outside).mean() > 0.3)

        v = _exit_vector(xy, kick)
        to_goal = np.array([np.sign(cx) * hx - cx, -cy])
        f["inward"] = 0.0 if v is None or np.linalg.norm(v) < 1e-6 else float(
            v @ to_goal / (np.linalg.norm(v) * np.linalg.norm(to_goal)) > np.cos(np.radians(75)) and np.sign(v[0]) == -np.sign(cx))
        f["fast_kick"] = float(np.nan_to_num(speed[kick: kick + 3]).max() >= cfg.kick_speed)

        # taker = nearest tracked player to the ball just before the kick
        ref = max(a, kick - 1); pxy, pids = trk.P[ref], trk.pid[ref]
        bx, by = xy[b]
        dist = np.hypot(pxy[:, 0] - bx, pxy[:, 1] - by)
        j = int(np.nanargmin(np.where(np.isnan(dist), np.inf, dist))) if np.isfinite(dist).any() else -1
        f["taker_near"] = float(j >= 0 and dist[j] < cfg.taker_radius)
        taker_id = int(pids[j]) if f["taker_near"] else -1

        in_box = (np.abs(pxy[:, 0] - np.sign(cx) * hx) < cfg.box_depth) & (np.abs(pxy[:, 1]) < cfg.box_half_width)
        f["box_crowd"] = float(in_box.sum() >= cfg.min_box_players)
        zseg = z[kick: kick + int(2 * FPS)]
        f["lofted"] = float(np.isfinite(zseg).any() and np.nanmax(zseg) > 1.5)
        score = sum(WEIGHTS[m] * val for m, val in f.items()) / sum(WEIGHTS.values())

        # extra description of the delivery
        e2 = min(n - 1, kick + int(2 * FPS))
        travel2s = float(np.hypot(*(xy[e2] - xy[kick - 1]))) if not np.isnan(xy[e2, 0]) else np.nan
        row = dict(base, kick=kick, kick_frame=int(trk.frame[kick]), timestamp=trk.ts[kick],
                   flag_dist_m=round(float(d_flag[k, a:b + 1].min()), 2), placement_seen=not gap_entry,
                   score=round(score, 2), **f,
                   peak_speed_ms=round(float(np.nan_to_num(speed[kick: kick + 15]).max()), 1),
                   peak_height_m=round(float(np.nanmax(zseg)), 1) if np.isfinite(zseg).any() else np.nan,
                   delivery_type="cross" if (f["lofted"] or (travel2s == travel2s and travel2s >= 15)) else "short",
                   taker_id=taker_id, box_players=int(in_box.sum()))
        if player_team is not None:
            tm = player_team.team_id.reindex(pids).to_numpy()
            row["taker_team_id"] = player_team.team_id.get(taker_id, np.nan) if taker_id > 0 else np.nan
            row["taker_name"] = player_team.player_name.get(taker_id, None) if taker_id > 0 else None
            # attackers = taker's team (fallback: unknown); defenders = the other team
            if not np.isnan(row["taker_team_id"]):
                row["box_attackers"] = int((in_box & (tm == row["taker_team_id"])).sum())
                row["box_defenders"] = int((in_box & (tm != row["taker_team_id"]) & ~np.isnan(tm)).sum())
        found.append(row)

    out = pd.DataFrame(found)
    if not out.empty:
        out["is_corner"] = out.score >= cfg.min_score
    return (out, pd.DataFrame(rejected)) if return_rejected else out

def validate_set_plays(trk, set_plays, player_team, cfg=CFG):
    """Detect deliveries within each phase window and retain one best result per phase."""
    pad = int(cfg.link_before_s * FPS)
    before = int((cfg.out_lookback_s + cfg.merge_gap_s + 3) * FPS)
    after = int((cfg.kick_window_s + 3) * FPS)
    candidates, rejected_rows, observed = [], [], set()

    for _, phase in set_plays.iterrows():
        period_idx = np.flatnonzero(trk.period == phase.period)
        if not len(period_idx):
            continue
        period_frames = trk.frame[period_idx]
        if np.any(np.diff(period_frames) < 0):
            raise ValueError(f"Tracking frames are not ordered in period {phase.period}")
        lo = int(np.searchsorted(period_frames, phase.frame_start - pad, side="left"))
        hi = int(np.searchsorted(period_frames, phase.frame_end, side="right"))
        if lo == hi:
            continue
        if np.isfinite(trk.ball[period_idx[lo:hi], :2]).all(axis=1).any():
            observed.add(phase["index"])
        start = max(0, lo - before)
        end = min(len(period_idx), hi + after)
        indices = period_idx[start:end]
        window = Tracking(*(getattr(trk, name)[indices] for name in
                            ("frame", "period", "ts", "ball", "detected", "P", "pid")))
        found, rejected = detect_corners(window, cfg, player_team, return_rejected=True)
        for table, target in ((found, candidates), (rejected, rejected_rows)):
            for _, row in table.iterrows():
                kick_frame = int(window.frame[int(row.kick)])
                if not phase.frame_start - pad <= kick_frame <= phase.frame_end:
                    continue
                result = row.to_dict()
                for col in ("start", "end", "kick"):
                    result[col] = int(indices[int(result[col])])
                result.update(phase_index=phase["index"], kick_frame=kick_frame,
                              frame_offset=kick_frame - phase.frame_start,
                              inside_phase=phase.frame_start <= kick_frame <= phase.frame_end)
                target.append(result)

    found = pd.DataFrame(candidates)
    if not found.empty:
        found["_distance"] = found.frame_offset.abs()
        found = (found.sort_values(["inside_phase", "_distance"], ascending=[False, True])
                 .drop_duplicates(["kick", "corner"])
                 .sort_values(["phase_index", "is_corner", "score", "_distance"],
                              ascending=[True, False, False, True])
                 .drop_duplicates("phase_index")
                 .drop(columns=["inside_phase", "_distance"]))
    else:
        found = pd.DataFrame(columns=["phase_index", "kick", "kick_frame", "timestamp", "corner",
                                      "score", "is_corner", "frame_offset"])
    rejected = pd.DataFrame(rejected_rows)
    return found, rejected, observed

@dataclass(frozen=True)
class RoleCfg:
    # --- penalty-area geometry (m), measured in the "corner frame" (see corner_frame) ---
    goal_half_width: float = 3.66
    six_yard_depth: float = 5.5
    six_yard_half_width: float = 9.16
    box_depth: float = 16.5
    box_half_width: float = 20.16
    post_zone_depth: float = 9.0      # near/far-post zones reach this far out from the goal line
    # --- ball contact detection ---
    min_flight_frames: int = 5        # ignore the first 0.5 s (ball still leaving the taker)
    contact_window_s: float = 4.0     # look this long after the kick for the first touch
    contact_radius: float = 1.5       # m, player-ball distance (xy) that counts as a touch
    max_contact_height: float = 3.0   # m, ball above this can't be played
    refine_frames: int = 3            # after the first near-ball frame, take the closest approach over this many frames
    header_min_z: float = 1.2         # m, ball at/above this at contact -> header
    fallback_frames: int = 20         # if no contact is found, judge "arrival" positions at kick + 2 s
    # --- movement ---
    run_min_dist: float = 4.0         # m moved between kick and arrival -> "runner"
    static_dist: float = 2.5          # m moved or less -> "static" (candidate blocker)
    # --- blockers ---
    gk_block_radius: float = 3.0      # static attacker this close to the GK at the kick
    screen_radius: float = 2.0        # static attacker this close to a defender at the kick
    # --- marking ---
    mark_window_frames: int = 10      # average distances over the 1 s before the kick
    mark_radius: float = 2.5          # m, mean separation for a pair to count as man-marking
    mark_pool_depth: float = 22.0     # only players this close to goal line are paired
    # --- other zones ---
    goal_line_depth: float = 2.5      # defender this close to the goal line = goal-line defender
    short_radius: float = 12.0        # within this of the corner flag (outside the box) = short-corner area
    edge_depth: float = 28.0          # beyond this from goal line = rest defence / counter cover
    man_share_hi: float = 0.6         # >= -> "man", <= man_share_lo -> "zonal", else "mixed"
    man_share_lo: float = 0.3
    # --- paper-inspired time-resolved marking ---
    mark_persistence_bonus: float = 1.5
    mark_switch_penalty: float = 0.8
    mark_confidence_floor: float = 2.5
    mark_confidence_scale: float = 0.7

RCFG = RoleCfg()

def corner_frame(xy, corner, cfg=CFG):
    """Raw pitch xy -> (d, y) in the *corner frame*, the same for every corner:
         d = distance from the goal line being attacked (0 = goal line, +ve = out into the pitch)
         y = lateral position, +ve = on the corner-taker's side  (near post side), 0 = centre of goal
    The corner name (BL/TL/BR/TR) tells us which goal is attacked and which side the taker is on."""
    sx = 1.0 if corner[1] == "R" else -1.0
    sy = 1.0 if corner[0] == "T" else -1.0
    xy = np.asarray(xy, float)
    return cfg.L / 2 - xy[..., 0] * sx, xy[..., 1] * sy

def zone_of(d, y, c=RCFG):
    """Mutually exclusive attacking-box zones from corner-frame coordinates."""
    d, y = np.asarray(d, float), np.asarray(y, float)
    conds = [np.isnan(d) | np.isnan(y),
             (d > c.box_depth) | (np.abs(y) > c.box_half_width),
             (d <= c.post_zone_depth) & (y > c.goal_half_width),
             (d <= c.post_zone_depth) & (y < -c.goal_half_width),
             d <= c.six_yard_depth,
             np.abs(y) <= c.six_yard_half_width,
             y > 0]
    names = ["unknown", "outside_box", "near_post", "far_post", "six_yard_central",
             "penalty_spot", "box_edge_near"]
    return np.select(conds, names, default="box_edge_far")

def positions_at(trk, t, pids):
    """xy of each player id at frame index t. Player order in `trk.P` can change between frames, so match by id."""
    row, out = trk.pid[t], np.full((len(pids), 2), np.nan)
    where = {int(p): i for i, p in enumerate(row) if p >= 0}
    for k, p in enumerate(pids):
        i = where.get(int(p))
        if i is not None:
            out[k] = trk.P[t, i]
    return out

def find_first_contact(trk, kick, taker_id, rc=RCFG):
    """First touch after the kick = closest (non-taker) player to a playable ball, judged over a short window
    that starts the first time anyone gets within `contact_radius` (so a bystander the ball merely passes
    doesn't beat the player who actually meets it). Returns (frame, player_id, distance) or None."""
    hi = min(len(trk), kick + int(rc.contact_window_s * FPS) + 1)
    best, first = None, None
    for t in range(kick + rc.min_flight_frames, hi):
        if first is not None and t > first + rc.refine_frames:
            break
        bx, by, bz = trk.ball[t]
        if np.isnan(bx) or (np.isfinite(bz) and bz > rc.max_contact_height):
            continue
        dist = np.hypot(trk.P[t, :, 0] - bx, trk.P[t, :, 1] - by)
        dist = np.where(np.isnan(dist) | (trk.pid[t] == taker_id) | (trk.pid[t] < 0), np.inf, dist)
        j = int(dist.argmin())
        if dist[j] <= rc.contact_radius:
            first = t if first is None else first
            if best is None or dist[j] < best[2]:
                best = (t, int(trk.pid[t, j]), float(dist[j]))
    return best

def classify_corner(trk, r, player_team, player_pos, rc=RCFG, cfg=CFG):
    """Label every tracked player for one delivery. `r` is one row of `linked`.
    Returns (roles_df, summary_dict) or (None, None) if the teams can't be resolved."""
    kick, corner = int(r["kick"]), r["corner"]
    atk_team = r.get("phase_team_id")
    if pd.isna(atk_team):
        atk_team = r.get("taker_team_id")
    if pd.isna(atk_team):
        return None, None
    taker_id = int(r["taker_id"]) if pd.notna(r.get("taker_id")) else -1

    # ---- 1. when / who first touched the ball --------------------------------------------------
    contact = find_first_contact(trk, kick, taker_id, rc)
    tc = contact[0] if contact else min(kick + rc.fallback_frames, len(trk) - 1)
    contact_pid = contact[1] if contact else -1
    zc_ball = trk.ball[tc, 2]
    is_header = bool(zc_ball >= rc.header_min_z) if np.isfinite(zc_ball) else None

    # ---- 2. who is on the pitch, which team, positions at kick and at 'arrival' -------------------
    pids = trk.pid[kick]
    pids = pids[(pids >= 0) & np.isfinite(trk.P[kick]).all(axis=1)]
    team = player_team.team_id.reindex(pids).to_numpy(float)
    pids, team = pids[~np.isnan(team)], team[~np.isnan(team)]
    n = len(pids)
    is_atk = team == atk_team
    is_taker = pids == taker_id

    P0 = positions_at(trk, kick, pids)
    Pc = positions_at(trk, tc, pids)
    Pc = np.where(np.isnan(Pc), P0, Pc)                                      # if lost, assume stayed put
    d0, y0 = corner_frame(P0, corner, cfg); dc, yc = corner_frame(Pc, corner, cfg)
    z0, zc = zone_of(d0, y0, rc), zone_of(dc, yc, rc)
    run_dist = np.hypot(*(Pc - P0).T)
    flag_dist = np.hypot(d0 - 0.0, y0 - cfg.W / 2)                           # distance to the corner flag

    # ---- 3. goalkeeper (defending) ---------------------------------------------------------------
    lab = player_pos.reindex(pids).to_numpy(object)
    is_gk = lab == "GK"
    dfn = np.flatnonzero(~is_atk)
    gk_i = None
    if len(dfn):
        cand = [i for i in dfn if is_gk[i]] or [dfn[np.argmin(d0[dfn])]]
        gk_i = min(cand, key=lambda i: d0[i])
        if not is_gk[gk_i] and d0[gk_i] > 8:                                  # fallback guess must be near goal
            gk_i = None
    def_gk = np.zeros(n, bool)
    if gk_i is not None:
        def_gk[gk_i] = True
    dist_gk = np.hypot(*(P0 - P0[gk_i]).T) if gk_i is not None else np.full(n, np.inf)

    # ---- 4. paper-inspired time-resolved man-marking -----------------------------
    marking_id = np.full(n, -1); marked_by = np.full(n, -1)
    mark_dist = np.full(n, np.nan); mark_confidence = np.zeros(n)
    mark_fraction = np.zeros(n); mark_switch_count = np.zeros(n, int)
    pool = d0 <= rc.mark_pool_depth
    D = np.flatnonzero(~is_atk & ~def_gk & pool)
    A = np.flatnonzero(is_atk & ~is_taker & pool)
    if len(D) and len(A):
        mark_start = max(0, kick - rc.mark_window_frames)
        mark_end = min(len(trk), tc + 1)
        frame_assignments = []
        previous = {}

        for t in range(mark_start, mark_end):
            Pt = positions_at(trk, t, pids)
            raw = np.hypot(Pt[D, None, 0] - Pt[A][None, :, 0],
                           Pt[D, None, 1] - Pt[A][None, :, 1])
            if np.isnan(raw).all():
                continue
            cost = np.where(np.isnan(raw), 1e3, raw)

            # Persistent assignments are preferred, while switches incur a small penalty.
            for aa, da in enumerate(D):
                prior_attacker = previous.get(int(pids[da]))
                for bb, ab in enumerate(A):
                    if prior_attacker == int(pids[ab]):
                        cost[aa, bb] -= rc.mark_persistence_bonus

            current = {}
            for aa, bb in zip(*linear_sum_assignment(cost)):
                da, ab = D[aa], A[bb]
                if raw[aa, bb] <= rc.mark_radius:
                    current[int(pids[da])] = int(pids[ab])
                    prior_attacker = previous.get(int(pids[da]))
                    if prior_attacker is not None and prior_attacker != int(pids[ab]):
                        mark_switch_count[da] += 1
            frame_assignments.append((t, current, raw))
            previous = current

        for da in D:
            assigned_distances = []
            assigned_count = 0
            last_attacker = None
            last_distance = np.nan
            for t, current, raw in frame_assignments:
                attacker = current.get(int(pids[da]))
                if attacker is not None:
                    aa = np.flatnonzero(D == da)[0]
                    bb = np.flatnonzero(A == np.flatnonzero(pids == attacker)[0])[0]
                    distance = raw[aa, bb]
                    if np.isfinite(distance):
                        assigned_distances.append(distance)
                        assigned_count += 1
                        if t == kick:
                            last_attacker = attacker
                        elif t < kick and last_attacker is None:
                            last_attacker = attacker
            mark_fraction[da] = assigned_count / max(1, len(frame_assignments))
            if assigned_distances:
                mean_distance = float(np.nanmean(assigned_distances))
                mark_dist[da] = mean_distance
                mark_confidence[da] = 1.0 / (1.0 + np.exp((mean_distance - rc.mark_confidence_floor) / rc.mark_confidence_scale))
                marking_id[da] = last_attacker if last_attacker is not None else -1

        marked_by = np.full(n, -1)
        for da in D:
            attacker = marking_id[da]
            if attacker >= 0:
                ab = np.flatnonzero(pids == attacker)
                if len(ab):
                    marked_by[ab[0]] = pids[da]
    is_marker = marking_id >= 0
    # nearest non-GK defender to each attacker at the kick (for "screen" blockers)
    near_def = np.full(n, np.inf)
    Dn = np.flatnonzero(~is_atk & ~def_gk)
    if len(Dn):
        near_def = np.hypot(P0[:, None, 0] - P0[None, Dn, 0], P0[:, None, 1] - P0[None, Dn, 1]).min(axis=1)

    # ---- 5. who made first contact ------------------------------------------------------------------
    ci = np.flatnonzero(pids == contact_pid)
    ci = int(ci[0]) if len(ci) else None
    if ci is not None:
        contact_zone = str(zc[ci])
    elif np.isfinite(trk.ball[tc, 0]):
        contact_zone_arr = np.asarray(zone_of(*corner_frame(trk.ball[tc, :2], corner, cfg), rc)).reshape(-1)
        contact_zone = str(contact_zone_arr[0]) if len(contact_zone_arr) else "unknown"
    else:
        contact_zone = "unknown"
    contact_side = None if ci is None else ("attack" if is_atk[ci] else "defence")
    htag = "header" if is_header else ("foot" if is_header is False else "contact")

    # ---- 6. labels --------------------------------------------------------------------------------------
    inbox = ~np.isin(z0, ["outside_box", "unknown"])
    static, mover = run_dist <= rc.static_dist, run_dist >= rc.run_min_dist
    arrive_grp = np.select([np.isin(zc, ["near_post"]), np.isin(zc, ["far_post"]),
                            np.isin(zc, ["six_yard_central", "penalty_spot"])],
                           ["near_post", "far_post", "central"], default="edge")

    label = np.full(n, "other", dtype=object)
    # attackers — later assignments in this block have LOWER priority (applied via `free` mask)
    free = is_atk.copy()
    def put(mask, text):
        m = mask & free
        label[m] = text if np.isscalar(text) else np.asarray(text, object)[m]
        free[m] = False
    put(is_taker, "taker")
    if ci is not None and is_atk[ci]:
        m = np.zeros(n, bool); m[ci] = True
        if r.get("delivery_type") == "short" and zc[ci] in ("outside_box", "box_edge_near", "box_edge_far"):
            put(m, "short_corner_receiver")
        elif zc[ci] in ("outside_box", "box_edge_near", "box_edge_far"):
            put(m, "edge_of_box_contact")
        else:
            put(m, f"{zc[ci]}_{htag}")
    put((flag_dist <= rc.short_radius) & ~inbox, "short_option")
    put(d0 > rc.edge_depth, "rest_defence")
    runner_name = {"near_post": "near_post_runner", "far_post": "far_post_runner",
                   "central": "central_runner", "edge": "edge_of_box_runner"}
    put(mover, np.array([runner_name[g] for g in arrive_grp], object))
    put(static & inbox & (dist_gk <= rc.gk_block_radius), "gk_blocker")
    put(static & inbox & (near_def <= rc.screen_radius), "screen_blocker")
    put(~inbox & (d0 <= rc.edge_depth), "edge_of_box")
    put(inbox, "other_box_attacker")
    # defenders
    free = ~is_atk
    put(def_gk, "goalkeeper")
    if ci is not None and not is_atk[ci]:
        m = np.zeros(n, bool); m[ci] = True
        put(m, f"clearance_{zc[ci]}" + ("_header" if is_header else ""))
    gl = (d0 <= rc.goal_line_depth) & (np.abs(y0) <= rc.goal_half_width + 2.5)
    put(gl & (y0 > 1.83), "goal_line_near_post"); put(gl & (y0 < -1.83), "goal_line_far_post"); put(gl, "goal_line_central")
    put((flag_dist <= rc.short_radius) & ~inbox, "short_corner_defender")
    put(is_marker, "man_marker")
    put(inbox, np.char.add("zonal_", z0.astype(str)).astype(object))
    put(d0 <= rc.edge_depth, "edge_of_box_cover")
    put(d0 > rc.edge_depth, "counter_cover")

    names = player_team.player_name.reindex(pids).to_numpy(object)
    roles = pd.DataFrame(dict(
        phase_index=r["phase_index"], kick=kick, corner=corner, player_id=pids, player_name=names,
        position=lab, side=np.where(is_atk, "attack", "defence"), label=label,
        d_goal=d0.round(1), y_lat=y0.round(1), zone_kick=z0, zone_arrival=zc,
        run_dist=run_dist.round(1), dist_to_gk=np.where(np.isfinite(dist_gk), dist_gk, np.nan).round(1),
        marking_id=marking_id, marked_by_id=marked_by, mark_dist=mark_dist.round(2),
        mark_confidence=mark_confidence.round(3), mark_fraction=mark_fraction.round(3),
        mark_switch_count=mark_switch_count,
        is_first_contact=(pids == contact_pid)))

    # ---- 7. one-row summary of the whole set piece -------------------------------------------------------
    a, d_ = roles[roles.side == "attack"], roles[roles.side == "defence"]
    n_man, n_zon = int((d_.label == "man_marker").sum()), int(d_.label.str.startswith("zonal_").sum())
    share = n_man / (n_man + n_zon) if (n_man + n_zon) else np.nan
    summ = dict(phase_index=r["phase_index"], kick=kick, corner=corner, atk_team_id=atk_team,
                delivery_type=r.get("delivery_type"), contact_found=contact is not None,
                contact_side=contact_side, contact_zone=contact_zone, contact_is_header=is_header,
                contact_player=None if ci is None else names[ci],
                contact_label=None if ci is None else label[ci], secs_to_contact=round((tc - kick) / FPS, 1),
                n_atk_in_box=int(((a.zone_kick != "outside_box") & (a.zone_kick != "unknown")).sum()),
                n_def_in_box=int(((d_.zone_kick != "outside_box") & (d_.zone_kick != "unknown")).sum()),
                n_man_markers=n_man, n_zonal=n_zon, man_share=round(share, 2) if share == share else np.nan,
                def_scheme=("unknown" if share != share else "man" if share >= rc.man_share_hi
                            else "zonal" if share <= rc.man_share_lo else "mixed"),
                n_blockers=int(a.label.isin(["gk_blocker", "screen_blocker"]).sum()),
                n_gk_blockers=int((a.label == "gk_blocker").sum()),
                n_runners=int(a.label.str.endswith("_runner").sum()),
                n_near_post_runners=int((a.label == "near_post_runner").sum()),
                has_short_option=bool((a.label == "short_option").any()),
                n_def_near_post_zone=int(((d_.zone_kick == "near_post") & (d_.label != "goalkeeper")).sum()),
                n_atk_near_post_zone=int((a.zone_kick == "near_post").sum()),
                n_rest_defence_atk=int((a.label == "rest_defence").sum()),
                n_unmarked_box_atk=int(((a.zone_kick.isin(["near_post", "far_post", "six_yard_central", "penalty_spot"]))
                                        & (a.marked_by_id < 0) & ~a.label.isin(["taker"])).sum()))
    return roles, summ

# ======================= END =======================


# =====================================================================================================
# NEW: multi-match wrapper
# =====================================================================================================
import dataclasses
import pickle


def find_data_root(start=None) -> Path | None:
    """Locate the folder that holds one sub-folder per match id (same search idea as the notebook's `_find`)."""
    here = Path(start or Path.cwd()).resolve()
    for root in (here, *here.parents):
        for rel in (Path("opendata") / "data" / "matches", Path("data") / "matches", Path("matches")):
            if (root / rel).is_dir():
                return root / rel
    return None


def match_files(match_id: int, root) -> dict:
    d = Path(root) / str(match_id)
    return dict(phases=d / f"{match_id}_phases_of_play.csv", events=d / f"{match_id}_dynamic_events.csv",
                tracking=d / f"{match_id}_tracking_extrapolated.jsonl", meta=d / f"{match_id}_match.json")


def _is_lfs_pointer(path: Path) -> bool:
    """A tracking file that is only a ~130-byte Git-LFS pointer (clone made without `git lfs pull`)."""
    try:
        if path.stat().st_size > 1024:
            return False
        return path.read_text(errors="ignore").startswith("version https://git-lfs")
    except OSError:
        return False


def load_match_list(matches_json, root=None) -> pd.DataFrame:
    """matches.json -> one row per match, plus which input files exist on disk.

    NOTE: `status` is carried through but NOT used to filter.  In the supplied list, match 1953632 is labelled
    "not_started" although its phases / events / tracking exist and its own match.json has a 1-1 scoreline, so file
    availability is the only reliable test of "do I have data for this match"."""
    rows = []
    for m in json.load(open(matches_json, encoding="utf-8")):
        row = dict(match_id=m["id"], date_time=pd.to_datetime(m["date_time"]), status=m.get("status"),
                   home_team_id=m["home_team"]["id"], home_team=m["home_team"]["short_name"],
                   away_team_id=m["away_team"]["id"], away_team=m["away_team"]["short_name"],
                   competition_id=m.get("competition_id"), season_id=m.get("season_id"))
        if root is not None:
            f = match_files(m["id"], root)
            row.update(has_phases=f["phases"].is_file(), has_events=f["events"].is_file(),
                       has_meta=f["meta"].is_file(),
                       has_tracking=f["tracking"].is_file() and not _is_lfs_pointer(f["tracking"]),
                       tracking_is_lfs_pointer=f["tracking"].is_file() and _is_lfs_pointer(f["tracking"]))
            row["usable"] = row["has_phases"] and row["has_events"] and row["has_tracking"]
        rows.append(row)
    return pd.DataFrame(rows).sort_values("date_time").reset_index(drop=True)


@dataclass
class CornerWindow:
    """One classified corner, condensed to arrays.  Time axis = frames relative to the kick (0 = kick).
    All coordinates are in the *corner frame* of `corner_frame()`:  d = metres from the attacked goal line,
    y = lateral metres, +ve = corner-taker's side (near post).  Positions are NaN where tracking is missing."""
    match_id: int
    phase_index: int
    corner: str                    # BL / TL / BR / TR
    kick_frame: int
    t_rel: np.ndarray              # (T,)   frame offsets, e.g. -15 .. +60
    pid: np.ndarray                # (n,)   player ids
    side: np.ndarray               # (n,)   "attack" / "defence"
    team_id: np.ndarray            # (n,)
    position: np.ndarray           # (n,)   listed position (GK, LCB, ...) or None
    label: np.ndarray              # (n,)   classify_corner() label  (NB: uses post-kick information)
    P: np.ndarray                  # (T, n, 2) player positions (d, y)
    ball: np.ndarray               # (T, 3)    ball (d, y, z)
    tc_rel: int                    # frames from kick to first contact (fallback kick+2 s if none found)
    contact_found: bool
    L: float
    W: float
    roles: pd.DataFrame            # per-player roles table for this corner
    meta: dict                     # one-row summaries: role_summary + event outcomes + names / dates

    @property
    def key(self):
        return (self.match_id, self.phase_index)


@dataclass
class MatchResult:
    match_id: int
    info: dict
    windows: list
    phase_checks: pd.DataFrame
    event_side: pd.DataFrame
    role_summary: pd.DataFrame
    coverage: dict


def _build_window(trk, r, roles_c, summ, cfg, match_id, pre, post, meta_extra) -> CornerWindow:
    kick, corner = int(r["kick"]), r["corner"]
    idx = np.arange(kick - pre, kick + post + 1)
    pids = roles_c.player_id.to_numpy()
    P_raw = np.full((len(idx), len(pids), 2), np.nan)
    ball_raw = np.full((len(idx), 3), np.nan)
    for j, t in enumerate(idx):
        if t < 0 or t >= len(trk) or trk.period[t] != trk.period[kick]:
            continue                                   # outside tracking / across a half boundary
        P_raw[j] = positions_at(trk, t, pids)
        ball_raw[j] = trk.ball[t]
    d, y = corner_frame(P_raw, corner, cfg)
    bd, by = corner_frame(ball_raw[:, :2], corner, cfg)
    tc_rel = int(round(float(summ["secs_to_contact"]) * FPS))
    tm = meta_extra["player_team"].team_id.reindex(pids).to_numpy(float)
    meta = {**summ, **{k: v for k, v in r.items() if k.startswith("ev_")}, **meta_extra["scalars"]}
    return CornerWindow(
        match_id=match_id, phase_index=int(r["phase_index"]), corner=corner, kick_frame=int(r["kick_frame"]),
        t_rel=idx - kick, pid=pids, side=roles_c.side.to_numpy(object), team_id=tm,
        position=roles_c.position.to_numpy(object), label=roles_c.label.to_numpy(object),
        P=np.stack([d, y], -1), ball=np.stack([bd, by, ball_raw[:, 2]], -1),
        tc_rel=tc_rel, contact_found=bool(summ["contact_found"]), L=cfg.L, W=cfg.W,
        roles=roles_c.reset_index(drop=True), meta=meta)


def process_match(match_id: int, root, cache_dir=None, pre: int = 15, post: int = 60,
                  force: bool = False, verbose: bool = True) -> MatchResult:
    """Run the whole notebook pipeline (sections 1-8) for ONE match and return compact results.

    pre / post : frames kept before / after the kick in each CornerWindow (10 fps -> 1.5 s / 6 s).
    Results are cached to <cache_dir>/match_<id>.pkl, so each ~90 MB tracking file is parsed only once."""
    cache = Path(cache_dir) / f"match_{match_id}.pkl" if cache_dir else None
    if cache is not None and cache.exists() and not force:
        with open(cache, "rb") as fh:
            return pickle.load(fh)
    t0 = time.perf_counter()
    f = match_files(match_id, root)
    for k in ("phases", "events", "tracking"):
        if not f[k].is_file():
            raise FileNotFoundError(f"match {match_id}: missing {f[k].name}")
    if _is_lfs_pointer(f["tracking"]):
        raise RuntimeError(f"match {match_id}: {f['tracking'].name} is a Git-LFS pointer, not the data. "
                           f"Run `git lfs pull` in the opendata repo.")

    # per-match pitch size (Cfg says "override from match metadata if available"; stadiums are 104-106 m long)
    meta_json = json.load(open(f["meta"], encoding="utf-8")) if f["meta"].is_file() else {}
    cfg = dataclasses.replace(CFG, L=float(meta_json.get("pitch_length") or CFG.L),
                              W=float(meta_json.get("pitch_width") or CFG.W))

    # ---- sections 1-2: phases, events, event-side corners (as in the notebook) ----
    ph = pd.read_csv(f["phases"])
    set_plays = ph[ph.team_in_possession_phase_type == "set_play"].copy()
    ev = pd.read_csv(f["events"], usecols=lambda c: c in EVENT_COLS, low_memory=False)
    player_team = (ev.dropna(subset=["player_id", "team_id"])
                     .drop_duplicates("player_id").set_index("player_id")[["team_id", "player_name", "team_shortname"]])
    player_pos = (ev.dropna(subset=["player_id", "player_position"])
                    .groupby("player_id").player_position.agg(lambda s: s.mode().iat[0]))
    ev_corners = event_corners(ph, ev, cfg)
    details = pd.DataFrame([corner_phase_details(r, ev) for _, r in set_plays.iterrows()])
    if details.empty:
        details = pd.DataFrame(columns=["phase_index", "first_receiver", "receiver_pos", "receive_in_box",
                                        "shot_taken", "n_passing_options", "n_cross_receiver_runs",
                                        "n_defender_engagements", "lead_to_shot", "lead_to_goal"])
    event_side = (ev_corners[["index", "period", "frame_start", "frame_end", "time_start", "team_in_possession_id",
                              "team_in_possession_shortname", "attacking_side", "duration", "corner_evidence",
                              "raw_x_start", "raw_y_start", "team_out_of_possession_phase_type"]]
                  .rename(columns={"index": "phase_index"}).merge(details, on="phase_index"))

    # ---- sections 3-4: tracking + validation of every set-play phase ----
    trk = load_tracking(f["tracking"])
    detections, rejected, observed = validate_set_plays(trk, set_plays, player_team, cfg)
    phase_info = (set_plays[["index", "period", "frame_start", "frame_end", "time_start",
                             "team_in_possession_id", "team_in_possession_shortname", "attacking_side"]]
                  .rename(columns={"index": "phase_index", "period": "phase_period",
                                   "team_in_possession_id": "phase_team_id",
                                   "team_in_possession_shortname": "phase_team"}))
    phase_checks = phase_info.merge(detections, on="phase_index", how="left")
    for c in ("is_corner", "score"):                                   # empty-detections guard
        if c not in phase_checks:
            phase_checks[c] = np.nan
    phase_checks["tracking_status"] = np.where(
        phase_checks.is_corner.eq(True), "corner",
        np.where(phase_checks.score.notna(), "below score threshold",
                 np.where(phase_checks.phase_index.isin(observed), "no corner detected", "no tracking data")))
    flag_x = phase_checks.corner.map({"BL": -1, "TL": -1, "BR": 1, "TR": 1}) if "corner" in phase_checks else np.nan
    side = phase_checks.attacking_side.map({"left_to_right": 1, "right_to_left": -1})
    phase_checks["end_ok"] = ((flag_x == side).where(flag_x.notna() & side.notna()).astype("boolean")
                             if "corner" in phase_checks else pd.NA)
    if "taker_team_id" in phase_checks:
        known = phase_checks.taker_team_id.notna() & phase_checks.phase_team_id.notna()
        phase_checks["team_ok"] = (phase_checks.taker_team_id == phase_checks.phase_team_id).where(known).astype("boolean")
    phase_checks = phase_checks.merge(details.add_prefix("ev_").rename(columns={"ev_phase_index": "phase_index"}),
                                      on="phase_index", how="left")
    linked = phase_checks[phase_checks.kick.notna()].copy() if "kick" in phase_checks else phase_checks.iloc[0:0].copy()

    # ---- section 8: role classification (cfg passed explicitly -> per-match pitch size is respected) ----
    windows, sums = [], []
    info = dict(match_id=match_id, pitch_length=cfg.L, pitch_width=cfg.W,
                home_team=(meta_json.get("home_team") or {}).get("short_name"),
                away_team=(meta_json.get("away_team") or {}).get("short_name"),
                date_time=meta_json.get("date_time"),
                score=f"{meta_json.get('home_team_score')}-{meta_json.get('away_team_score')}")
    todo = linked[linked.is_corner.eq(True)] if len(linked) else linked
    keep_cols = [c for c in ("phase_index", "phase_team", "time_start", "ev_shot_taken", "ev_lead_to_shot",
                             "ev_lead_to_goal") if c in linked.columns]
    team_names = player_team.drop_duplicates("team_id").set_index("team_id").team_shortname
    for _, r in todo.iterrows():
        ro, su = classify_corner(trk, r, player_team, player_pos, rc=RCFG, cfg=cfg)
        if ro is None:
            continue
        su = {**su, **{k: r[k] for k in keep_cols if k not in su}}
        extra = dict(player_team=player_team,
                     scalars=dict(period=r.get("phase_period"), taker_id=r.get("taker_id"),
                                  taker_name=r.get("taker_name"), phase_team_id=r.get("phase_team_id"),
                                  match_id=match_id,
                                  **{k: r[k] for k in r.index if k.startswith("ev_")}))
        w = _build_window(trk, r, ro, su, cfg, match_id, pre, post, extra)
        dteam = w.team_id[w.side == "defence"]
        dteam = dteam[~np.isnan(dteam)]
        w.meta["def_team_id"] = int(pd.Series(dteam).mode().iat[0]) if len(dteam) else np.nan
        w.meta["atk_team_name"] = team_names.get(w.meta["atk_team_id"])
        w.meta["def_team_name"] = team_names.get(w.meta["def_team_id"])
        windows.append(w); sums.append(su)
    role_summary = pd.DataFrame(sums)
    cov = dict(match_id=match_id, set_play_phases=len(set_plays), event_side_corners=len(event_side),
               tracking_corners=int(phase_checks.is_corner.eq(True).sum()),
               classified=len(windows), seconds=round(time.perf_counter() - t0, 1))
    res = MatchResult(match_id, info, windows, phase_checks, event_side, role_summary, cov)
    if verbose:
        print(f"  match {match_id}: {cov['set_play_phases']} set-play phases | {cov['event_side_corners']} event-side "
              f"corners | {cov['tracking_corners']} tracking-validated | {cov['classified']} classified  "
              f"({cov['seconds']} s, pitch {cfg.L:g}x{cfg.W:g})")
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        with open(cache, "wb") as fh:
            pickle.dump(res, fh)
    return res


def process_all(matches: pd.DataFrame, root, cache_dir=None, **kw):
    """Run process_match for every usable row of `matches` (from load_match_list).  A failure in one match is
    recorded in the coverage table instead of aborting the run.  Returns (results: dict, coverage: DataFrame)."""
    results, cov = {}, []
    for _, m in matches.iterrows():
        mid = int(m.match_id)
        try:
            if "usable" in m and not m.usable:
                raise FileNotFoundError("input files missing" + (" (tracking is a Git-LFS pointer)"
                                                                 if m.get("tracking_is_lfs_pointer") else ""))
            res = process_match(mid, root, cache_dir, **kw)
            results[mid] = res
            cov.append({**res.coverage, "error": ""})
        except Exception as e:                                   # noqa: BLE001 - report, don't abort
            print(f"  match {mid}: SKIPPED - {type(e).__name__}: {e}")
            cov.append(dict(match_id=mid, error=f"{type(e).__name__}: {e}"))
    cov = pd.DataFrame(cov).merge(matches[["match_id", "date_time", "home_team", "away_team", "status"]], on="match_id")
    return results, cov
