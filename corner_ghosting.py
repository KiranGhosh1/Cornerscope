"""
corner_ghosting.py
==================
Role-conditioned "ghosting" for corner kicks + a Defensive Error Score (DES).

Pipeline (see `02_corner_ghosting.ipynb` for the runnable version)
-------------------------------------------------------------------------------
1.  `prepare_contexts`   CornerWindow  ->  Ctx   (interpolated tracking, QC, *pre-kick* defender roles, marking pairs)
2.  `build_training`     one-step samples: "from this state, how does a defender in this role move in the next 0.5 s?"
3.  Ghost models         HierRidge (pooled ridge + shrunk per-role residual ridge) | PooledRidge | GBM | baselines
4.  `rollout_ctx`        generates a ghost trajectory per defender: start where he really was at the kick, then keep
                         applying the learned role policy while the real ball / real attackers move as they did.
5.  `Scorer`             standardises ghost deviations per role & horizon (using OUT-OF-FOLD rollouts only), adds the
                         other components and combines everything into DES.  Higher = worse defending.
6.  Validation helpers   match-grouped splits, tuning, baselines, cross-fitting, validity (AUC with cluster-bootstrap CI).

Conventions
-----------
* Coordinates are the *corner frame* from 01_corner_detection_and_roles.ipynb: d = metres from the attacked goal line, y = lateral, +ve = taker side.
* 10 fps tracking; one ghost step = `GhostCfg.step` frames (default 5 = 0.5 s).
* Anything that is *fitted* (ghost models, deviation statistics, component standardisation) is fitted on training
  matches only, and training corners are always scored out-of-fold (by a model that never saw their match).
"""
from __future__ import annotations

import dataclasses
import itertools
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr

from corner_pipeline import FPS, RCFG, CornerWindow, zone_of

DT = 1.0 / FPS
G_ACC = 9.81


# =====================================================================================================
# 0. configuration
# =====================================================================================================
@dataclass(frozen=True)
class GhostCfg:
    step: int = 5                    # frames per ghost step (0.5 s)
    min_h: int = 10                  # shortest horizon scored (1.0 s) even if contact is earlier
    max_h: int = 40                  # longest horizon scored (4.0 s), same cap as the contact search
    train_stride: int = 1            # start-frame stride for one-step training samples
    interp_limit: int = 8            # max gap (frames) bridged by linear interpolation
    min_ball_cov: float = 0.5        # QC: share of frames in [kick, kick+H] with a tracked ball
    pre_mark_frames: int = 10        # man-marking pairing uses the 1 s BEFORE the kick only
    att_pool_depth: float = 30.0     # attackers further than this from goal are ignored as "nearest attacker"
    max_land_t: float = 4.0          # cap on the ballistic landing-time estimate (s)
    # model
    model: str = "hier_ridge"        # hier_ridge | pooled_ridge | gbm | stationary | const_velocity
    alpha_pool: float = 30.0         # ridge strength, pooled model (features standardised)
    alpha_role: float = 300.0        # ridge strength, per-role residual models (larger = shrink harder to pooled)
    min_role_rows: int = 400         # a role needs this many training rows for its own model, else its family / pooled


@dataclass(frozen=True)
class ScoreCfg:
    # how much each defender counts toward the corner's ghost score (0 = ignored)
    role_weights: dict = field(default_factory=lambda: dict(
        gk=0.5, goal_line=1.0, man_marker=1.0, zonal=1.0, cover=0.5, counter=0.0, other=0.0))
    # process score = weighted mean of the z-scored components below; FIXED A PRIORI (do not tune on outcomes)
    w_ghost: float = 0.40
    w_exposure: float = 0.35
    w_contact: float = 0.25
    # DES = (1 - w_outcome) * process + w_outcome * z(outcome).  Validation of the *process* score against
    # outcomes is done with the outcome term excluded, so it is not circular.
    w_outcome: float = 0.20
    # attacker "openness" at first contact
    open_lo: float = 1.5             # nearest defender closer than this -> attacker fully marked
    open_hi: float = 4.0             # ... further than this -> fully free
    expo_scale: float = 6.0          # proximity-to-ball weight exp(-dist/scale)
    min_dev_n: int = 20              # min samples for a (family, step) deviation statistic, else pooled over families
    step_cap: int = 8                # steps beyond this share one statistic


def family_of(role: str) -> str:
    if role == "goalkeeper":
        return "gk"
    if role.startswith("goal_line"):
        return "goal_line"
    if role == "man_marker":
        return "man_marker"
    if role.startswith("zonal_"):
        return "zonal"
    if role in ("edge_of_box_cover", "short_corner_defender"):
        return "cover"
    if role == "counter_cover":
        return "counter"
    return "other"


# =====================================================================================================
# 1. contexts: interpolation, QC, leakage-free setup roles
# =====================================================================================================
@dataclass
class Ctx:
    w: CornerWindow
    k0: int                    # index of the kick on the window's time axis
    H: int                     # scored horizon in frames (multiple of step)
    P: np.ndarray              # (T, n, 2) interpolated positions (d, y)
    B: np.ndarray              # (T, 3)    interpolated + filled ball (d, y, z)
    def_idx: np.ndarray        # (m,) rows of P that are defenders (ghosted)
    att_idx: np.ndarray        # (a,) rows of P that are attackers (non-taker, near goal)
    mark: np.ndarray           # (m,) index into att_idx of the attacker each defender marks pre-kick, else -1
    setup_role: np.ndarray     # (m,) pre-kick role (no post-kick information)
    family: np.ndarray         # (m,)
    ok: bool = True
    reason: str = ""

    @property
    def key(self):
        return (self.w.match_id, self.w.phase_index)

    @property
    def match_id(self):
        return self.w.match_id


def _interp(arr, limit):
    T = arr.shape[0]
    df = pd.DataFrame(arr.reshape(T, -1)).interpolate(method="linear", limit=limit, limit_area="inside")
    return df.to_numpy().reshape(arr.shape)


def _setup_roles(w: CornerWindow, k0: int, rc, gcfg: GhostCfg):
    """Defender roles from kick-time information ONLY.

    Why not reuse `classify_corner` labels?  It overwrites the label of the player who first touches the ball with
    `clearance_<zone>` and its man-marking window runs on to first contact, i.e. both use post-kick information.
    Conditioning a ghost on them would leak the outcome.  Same priority order as the pipeline classifier otherwise."""
    n = len(w.pid)
    P0 = w.P[k0]
    d0, y0 = P0[:, 0], P0[:, 1]
    lab = w.roles.label.to_numpy(object)
    is_def = w.side == "defence"
    is_atk = ~is_def
    is_gk, is_taker = lab == "goalkeeper", lab == "taker"           # both decided from pre-kick information
    zone = zone_of(d0, y0, rc)
    flag_dist = np.hypot(d0, y0 - w.W / 2)
    inbox = ~np.isin(zone, ["outside_box", "unknown"])

    mark_att = np.full(n, -1)
    D = np.flatnonzero(is_def & ~is_gk & (d0 <= rc.mark_pool_depth))
    A = np.flatnonzero(is_atk & ~is_taker & (d0 <= rc.mark_pool_depth))
    if len(D) and len(A):
        seg = w.P[max(0, k0 - gcfg.pre_mark_frames): k0 + 1]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            diff = seg[:, D, :][:, :, None, :] - seg[:, A, :][:, None, :, :]      # (frames, |D|, |A|, 2)
            dist = np.nanmean(np.hypot(diff[..., 0], diff[..., 1]), axis=0)
        cost = np.where(np.isnan(dist), 1e3, dist)
        for a_, b_ in zip(*linear_sum_assignment(cost)):
            if dist[a_, b_] <= rc.mark_radius:
                mark_att[D[a_]] = A[b_]

    zone_map = {"near_post": "near_post", "far_post": "far_post", "six_yard_central": "six_yard",
                "penalty_spot": "penalty_spot", "box_edge_near": "box_edge", "box_edge_far": "box_edge"}
    role = np.full(n, "", object)
    for i in np.flatnonzero(is_def):
        if is_gk[i]:
            role[i] = "goalkeeper"
        elif d0[i] <= rc.goal_line_depth and abs(y0[i]) <= rc.goal_half_width + 2.5:
            role[i] = ("goal_line_near_post" if y0[i] > 1.83 else
                       "goal_line_far_post" if y0[i] < -1.83 else "goal_line_central")
        elif flag_dist[i] <= rc.short_radius and not inbox[i]:
            role[i] = "short_corner_defender"
        elif mark_att[i] >= 0:
            role[i] = "man_marker"
        elif inbox[i]:
            role[i] = "zonal_" + zone_map.get(str(zone[i]), str(zone[i]))
        elif d0[i] <= rc.edge_depth:
            role[i] = "edge_of_box_cover"
        else:
            role[i] = "counter_cover"
    return role, mark_att, is_taker


def prepare_contexts(windows, gcfg: GhostCfg = GhostCfg(), rc=RCFG):
    """CornerWindow list -> Ctx list.  Contexts that fail QC are kept with `ok=False` and a reason (see `qc_table`)."""
    out = []
    K = gcfg.step
    for w in windows:
        k0 = int(np.flatnonzero(w.t_rel == 0)[0])
        H = int(np.clip(w.tc_rel, gcfg.min_h, gcfg.max_h)) // K * K
        P = _interp(w.P.copy(), gcfg.interp_limit)
        Braw = w.ball.copy()
        B = _interp(Braw, gcfg.interp_limit)
        B = pd.DataFrame(B).ffill().bfill().to_numpy()
        role, mark_att, is_taker = _setup_roles(w, k0, rc, gcfg)
        def_idx = np.flatnonzero(w.side == "defence")
        att_idx = np.flatnonzero((w.side == "attack") & ~is_taker & (P[k0, :, 0] <= gcfg.att_pool_depth))
        pos_in_att = {int(j): q for q, j in enumerate(att_idx)}
        mark = np.array([pos_in_att.get(int(mark_att[i]), -1) for i in def_idx])
        reason = ""
        hi = min(k0 + H, len(w.t_rel) - 1)
        if k0 - K < 0 or k0 + H > len(w.t_rel) - 1:
            reason = "window too short"
        elif np.isfinite(Braw[k0: hi + 1, 0]).mean() < gcfg.min_ball_cov:
            reason = "ball rarely tracked after kick"
        elif len(def_idx) < 8:
            reason = "fewer than 8 defenders tracked"
        elif np.isnan(B).any():
            reason = "no ball data"
        out.append(Ctx(w=w, k0=k0, H=H, P=P, B=B, def_idx=def_idx, att_idx=att_idx, mark=mark,
                       setup_role=role[def_idx], family=np.array([family_of(r) for r in role[def_idx]], object),
                       ok=reason == "", reason=reason))
    return out


def qc_table(ctxs) -> pd.DataFrame:
    return pd.DataFrame([dict(match_id=c.match_id, phase_index=c.w.phase_index, ok=c.ok, reason=c.reason,
                              horizon_s=c.H / FPS, n_defenders=len(c.def_idx), contact_found=c.w.contact_found)
                         for c in ctxs])


# =====================================================================================================
# 2. features (ONE function used for training samples and for ghost roll-outs)
# =====================================================================================================
FEATURES = ["d", "y", "vd", "vy", "disp_d", "disp_y",
            "ball_d", "ball_y", "ball_z", "ball_vd", "ball_vy",
            "ball_rel_d", "ball_rel_y", "ball_dist",
            "land_rel_d", "land_rel_y", "land_dist", "t_land",
            "has_mark", "mark_rel_d", "mark_rel_y", "mark_vd", "mark_vy",
            "nearest_att_rel_d", "nearest_att_rel_y", "nearest_att_dist",
            "t_since_kick"]


def features_at(ctx: Ctx, k: int, own, own_prev, own0, gcfg: GhostCfg):
    """State features for every defender at frame index `k`.

    own / own_prev / own0 : (m, 2) the defenders' positions now, one step ago and at the kick.  In training these are
    the real positions; in a roll-out they are the *ghost's* positions.  Everything else (ball, attackers) is the real
    tracking, and only uses frames <= k (causal).  The ball's landing point is a ballistic estimate from its current
    height and vertical speed."""
    K = gcfg.step
    tK = K * DT
    b, bp = ctx.B[k], ctx.B[k - K]
    bv = (b[:2] - bp[:2]) / tK
    bvz = (b[2] - bp[2]) / tK
    z = max(float(b[2]), 0.0)
    t_land = float(np.clip((bvz + np.sqrt(bvz ** 2 + 2 * G_ACC * z)) / G_ACC, 0.0, gcfg.max_land_t))
    land = b[:2] + bv * t_land
    v = (own - own_prev) / tK
    m = len(own)

    a_now, a_prev = ctx.P[k, ctx.att_idx], ctx.P[k - K, ctx.att_idx]
    has = ctx.mark >= 0
    safe = np.where(has, ctx.mark, 0)
    if len(ctx.att_idx):
        m_now, m_prev = a_now[safe], a_prev[safe]
    else:
        m_now = m_prev = own
    has = has & np.isfinite(m_now).all(1) & np.isfinite(m_prev).all(1)
    m_now = np.where(has[:, None], m_now, own)
    m_prev = np.where(has[:, None], m_prev, own)
    m_rel, m_vel = m_now - own, (m_now - m_prev) / tK

    if len(ctx.att_idx):
        dm = np.hypot(own[:, None, 0] - a_now[None, :, 0], own[:, None, 1] - a_now[None, :, 1])
        dm = np.where(np.isfinite(dm), dm, np.inf)
        j = dm.argmin(1)
        na_dist = dm[np.arange(m), j]
        na_rel = np.where(np.isfinite(na_dist)[:, None], a_now[j] - own, 0.0)
        na_dist = np.where(np.isfinite(na_dist), na_dist, 40.0)
    else:
        na_rel, na_dist = np.zeros((m, 2)), np.full(m, 40.0)

    br, lr = b[:2] - own, land - own
    X = np.column_stack([
        own, v, own - own0,
        np.tile(b, (m, 1)), np.tile(bv, (m, 1)),
        br, np.hypot(*br.T),
        lr, np.hypot(*lr.T), np.full(m, t_land),
        has.astype(float), m_rel, m_vel,
        na_rel, na_dist,
        np.full(m, (k - ctx.k0) * DT)])
    return X


def build_training(ctxs, gcfg: GhostCfg):
    """One-step samples from every QC-ok corner: state at frame k -> displacement over the next `step` frames."""
    K = gcfg.step
    Xs, Ys, roles, match, key, pid = [], [], [], [], [], []
    for c in ctxs:
        if not c.ok:
            continue
        own0 = c.P[c.k0, c.def_idx]
        for k in range(c.k0, c.k0 + c.H - K + 1, gcfg.train_stride):
            own, prev, nxt = c.P[k, c.def_idx], c.P[k - K, c.def_idx], c.P[k + K, c.def_idx]
            X, Y = features_at(c, k, own, prev, own0, gcfg), nxt - own
            good = np.isfinite(X).all(1) & np.isfinite(Y).all(1)
            Xs.append(X[good]); Ys.append(Y[good]); roles.append(c.setup_role[good])
            match.append(np.full(good.sum(), c.match_id)); key.append(np.full(good.sum(), c.w.phase_index))
            pid.append(c.w.pid[c.def_idx][good])
    if not Xs:
        return dict(X=np.zeros((0, len(FEATURES))), Y=np.zeros((0, 2)), role=np.array([], object),
                    match=np.array([]), phase=np.array([]), pid=np.array([]))
    return dict(X=np.vstack(Xs), Y=np.vstack(Ys), role=np.concatenate(roles), match=np.concatenate(match),
                phase=np.concatenate(key), pid=np.concatenate(pid))


# =====================================================================================================
# 3. ghost models  (all share  .fit(X, Y, roles)  /  .predict(X, roles) -> (n, 2) displacement)
# =====================================================================================================
class _Ridge:
    """Closed-form ridge on standardised features with an unpenalised intercept."""

    def fit(self, X, Y, alpha):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        Z = (X - self.mu) / self.sd
        self.ym = Y.mean(0)
        self.W = np.linalg.solve(Z.T @ Z + alpha * np.eye(Z.shape[1]), Z.T @ (Y - self.ym))
        return self

    def predict(self, X):
        return ((X - self.mu) / self.sd) @ self.W + self.ym


class Stationary:
    name = "stationary"

    def fit(self, X, Y, roles):
        return self

    def predict(self, X, roles):
        return np.zeros((len(X), 2))


class ConstVelocity:
    """Keep moving at the current velocity, scaled by one fitted damping factor."""
    name = "const_velocity"

    def __init__(self, gcfg):
        self.K = gcfg.step

    def fit(self, X, Y, roles):
        v = X[:, [FEATURES.index("vd"), FEATURES.index("vy")]] * self.K * DT
        self.gain = float((v * Y).sum() / max((v * v).sum(), 1e-9))
        return self

    def predict(self, X, roles):
        return self.gain * X[:, [FEATURES.index("vd"), FEATURES.index("vy")]] * self.K * DT


class HierRidge:
    """Partial pooling: pooled ridge + a more strongly shrunk ridge on the residuals for each role.

    A role gets its own residual model only if it has >= min_role_rows training rows; otherwise its role *family*
    (goal_line, zonal, ...) is tried, otherwise it just uses the pooled model.  `use_roles=False` gives the plain
    pooled baseline."""

    def __init__(self, gcfg: GhostCfg, use_roles: bool = True):
        self.g, self.use_roles = gcfg, use_roles
        self.name = "hier_ridge" if use_roles else "pooled_ridge"

    def fit(self, X, Y, roles):
        self.pool = _Ridge().fit(X, Y, self.g.alpha_pool)
        self.resid, self.route, self.route_family = {}, {}, {}
        if not self.use_roles or len(X) == 0:
            return self
        res = Y - self.pool.predict(X)
        fam = np.array([family_of(r) for r in roles], object)
        cnt_r, cnt_f = pd.Series(roles).value_counts(), pd.Series(fam).value_counts()
        for r in np.unique(roles):
            f = family_of(r)
            if cnt_r[r] >= self.g.min_role_rows:
                self.route[r] = ("role", r)
            elif cnt_f[f] >= self.g.min_role_rows:
                self.route[r] = ("family", f)
        for kind, name in set(self.route.values()):
            m = (roles == name) if kind == "role" else (fam == name)
            self.resid[(kind, name)] = _Ridge().fit(X[m], res[m], self.g.alpha_role)
        self.route_family = {f: ("family", f) for (kind, f) in self.resid if kind == "family"}
        return self

    def predict(self, X, roles):
        out = self.pool.predict(X)
        if not self.resid:
            return out
        keys = np.empty(len(roles), object)
        for i, r in enumerate(roles):
            keys[i] = self.route.get(r) or self.route_family.get(family_of(r))
        for key in set(k for k in keys if k is not None):
            m = np.array([k == key for k in keys])
            out[m] += self.resid[key].predict(X[m])
        return out


class RoleGBM:
    """Gradient boosting with the role family as a categorical feature (a more flexible challenger)."""
    name = "gbm"

    def __init__(self, gcfg):
        self.g = gcfg

    def _fam(self, roles):
        return np.array([self.codes.get(family_of(r), len(self.codes)) for r in roles], float)[:, None]

    def fit(self, X, Y, roles):
        from sklearn.ensemble import HistGradientBoostingRegressor
        self.codes = {f: i for i, f in enumerate(sorted(set(family_of(r) for r in roles)))}
        XX = np.hstack([X, self._fam(roles)])
        cat = [False] * X.shape[1] + [True]
        self.m = [HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                                min_samples_leaf=50, l2_regularization=1.0,
                                                categorical_features=cat, random_state=0).fit(XX, Y[:, j])
                  for j in range(2)]
        return self

    def predict(self, X, roles):
        XX = np.hstack([X, self._fam(roles)])
        return np.column_stack([m.predict(XX) for m in self.m])


def make_model(gcfg: GhostCfg, kind: str | None = None):
    kind = kind or gcfg.model
    return {"hier_ridge": lambda: HierRidge(gcfg, True), "pooled_ridge": lambda: HierRidge(gcfg, False),
            "gbm": lambda: RoleGBM(gcfg), "stationary": lambda: Stationary(),
            "const_velocity": lambda: ConstVelocity(gcfg)}[kind]()


def fit_ghost(train_ctxs, gcfg: GhostCfg, kind: str | None = None):
    tr = build_training(train_ctxs, gcfg)
    model = make_model(gcfg, kind).fit(tr["X"], tr["Y"], tr["role"])
    model.n_train_rows = len(tr["X"])
    return model


# =====================================================================================================
# 4. ghost trajectories
# =====================================================================================================
@dataclass
class GhostRollout:
    ctx: Ctx
    G: np.ndarray        # (S+1, m, 2) ghost positions at kick, +0.5 s, +1.0 s, ...
    A: np.ndarray        # (S+1, m, 2) actual positions at the same instants
    dev: np.ndarray      # (S+1, m)    |actual - ghost| in metres (NaN where the actual position is missing)


def rollout_ctx(ctx: Ctx, model, gcfg: GhostCfg) -> GhostRollout:
    """Ghost for every defender: start from the REAL position at the kick, then repeatedly apply the learned role policy
    (`model`) to the ghost's own state while the real ball and real attackers do what they really did."""
    K, S = gcfg.step, ctx.H // gcfg.step
    A = np.stack([ctx.P[ctx.k0 + s * K, ctx.def_idx] for s in range(S + 1)])
    G = np.zeros_like(A)
    G[0] = A[0]
    prev = ctx.P[ctx.k0 - K, ctx.def_idx]
    prev = np.where(np.isfinite(prev), prev, G[0])
    for s in range(S):
        k = ctx.k0 + s * K
        X = features_at(ctx, k, G[s], prev if s == 0 else G[s - 1], G[0], gcfg)
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        G[s + 1] = G[s] + model.predict(X, ctx.setup_role)
    dev = np.hypot(A[..., 0] - G[..., 0], A[..., 1] - G[..., 1])
    return GhostRollout(ctx, G, A, dev)


def ghost_trajectories(rollouts, hz: float | None = None) -> pd.DataFrame:
    """Long table of ghost vs actual paths.  hz=None -> one row per 0.5 s step; hz=10 -> linearly interpolated to 10 Hz."""
    rows = []
    for r in rollouts:
        c, S = r.ctx, r.G.shape[0] - 1
        t_step = np.arange(S + 1) * (c.H // S) / FPS
        t_out = t_step if hz is None else np.arange(0, t_step[-1] + 1e-9, 1.0 / hz)
        for i, j in enumerate(c.def_idx):
            gd, gy = (np.interp(t_out, t_step, r.G[:, i, q]) for q in (0, 1))
            ad, ay = (np.interp(t_out, t_step, r.A[:, i, q]) for q in (0, 1))
            rows.append(pd.DataFrame(dict(
                match_id=c.match_id, phase_index=c.w.phase_index, player_id=c.w.pid[j], setup_role=c.setup_role[i],
                t_s=t_out, ghost_d=gd, ghost_y=gy, actual_d=ad, actual_y=ay, dev_m=np.hypot(ad - gd, ay - gy))))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


# =====================================================================================================
# 5. scoring
# =====================================================================================================
class DevStats:
    """Typical ghost deviation per (role family, step), estimated from OUT-OF-FOLD training roll-outs.
    Deviations are right-skewed, so statistics are taken on log1p(metres).  z>0 = further from the ghost than usual."""

    def fit(self, rollouts, scfg: ScoreCfg):
        self.scfg = scfg
        rows = []
        for r in rollouts:
            for i, fam in enumerate(r.ctx.family):
                if scfg.role_weights.get(fam, 0) <= 0:
                    continue
                for s in range(1, r.dev.shape[0]):
                    if np.isfinite(r.dev[s, i]):
                        rows.append((fam, min(s, scfg.step_cap), np.log1p(r.dev[s, i])))
        df = pd.DataFrame(rows, columns=["fam", "s", "x"])
        self.by_fs = df.groupby(["fam", "s"]).x.agg(["mean", "std", "count"])
        self.by_s = df.groupby("s").x.agg(["mean", "std", "count"])
        return self

    def z(self, fam, s, dev):
        s = min(s, self.scfg.step_cap)
        st = self.by_fs.loc[(fam, s)] if (fam, s) in self.by_fs.index else None
        if st is None or st["count"] < self.scfg.min_dev_n or not np.isfinite(st["std"]):
            st = self.by_s.loc[s]
        return (np.log1p(dev) - st["mean"]) / max(float(st["std"]), 0.05)


def exposure_at_contact(ctx: Ctx, scfg: ScoreCfg, rc=RCFG):
    """Space left to attackers when the ball arrives: sum over attackers in the box of
    openness (nearest defender distance, 0 = tight, 1 = free) x closeness to the ball.  Returns (exposure, n_free_near)."""
    w = ctx.w
    kc = min(ctx.k0 + int(max(w.tc_rel, 0)), len(w.t_rel) - 1)
    P, ball = ctx.P[kc], ctx.B[kc, :2]
    taker = w.roles.label.to_numpy(object) == "taker"
    atk = np.flatnonzero((w.side == "attack") & ~taker & np.isfinite(P).all(1))
    dfn = np.array([j for j in ctx.def_idx if np.isfinite(P[j]).all()], int)
    if not len(atk) or not len(dfn):
        return np.nan, np.nan
    a = P[atk]
    inbox = (a[:, 0] <= rc.box_depth) & (np.abs(a[:, 1]) <= rc.box_half_width)
    a = a[inbox]
    if not len(a):
        return 0.0, 0.0
    nd = np.hypot(a[:, None, 0] - P[dfn][None, :, 0], a[:, None, 1] - P[dfn][None, :, 1]).min(1)
    open_ = np.clip((nd - scfg.open_lo) / (scfg.open_hi - scfg.open_lo), 0, 1)
    db = np.hypot(a[:, 0] - ball[0], a[:, 1] - ball[1])
    return float((open_ * np.exp(-db / scfg.expo_scale)).sum()), float(((nd > 3.0) & (db < 8.0)).sum())


def _num(v, default=np.nan):
    try:
        out = float(v)
        return out if np.isfinite(out) else default
    except (TypeError, ValueError):
        return default


def corner_tables(rollouts, dev_stats: DevStats, scfg: ScoreCfg):
    """Raw (unstandardised) components for every corner + one row per scored defender."""
    crow, drow = [], []
    for r in rollouts:
        c, w = r.ctx, r.ctx.w
        S = r.dev.shape[0] - 1
        zs, devs, wts = [], [], []
        for i, (fam, role) in enumerate(zip(c.family, c.setup_role)):
            wt = scfg.role_weights.get(fam, 0.0)
            ok = np.isfinite(r.dev[1:, i])
            zi = np.mean([dev_stats.z(fam, s, r.dev[s, i]) for s in range(1, S + 1) if ok[s - 1]]) if ok.any() else np.nan
            mdev = float(np.nanmean(r.dev[1:, i])) if ok.any() else np.nan
            name = w.roles.player_name.iloc[c.def_idx[i]] if "player_name" in w.roles else None
            drow.append(dict(match_id=c.match_id, phase_index=w.phase_index, player_id=int(w.pid[c.def_idx[i]]),
                             player_name=name, setup_role=role, family=fam, weight=wt, mean_dev_m=mdev,
                             end_dev_m=float(r.dev[S, i]), ghost_z=zi))
            if wt > 0 and np.isfinite(zi):
                zs.append(zi); devs.append(mdev); wts.append(wt)
        wts = np.array(wts)
        expo, n_free = exposure_at_contact(c, scfg)
        side = w.meta.get("contact_side")
        m = w.meta
        crow.append(dict(
            match_id=c.match_id, phase_index=w.phase_index, period=m.get("period"), time_start=m.get("time_start"),
            attacking_team=m.get("atk_team_name"), defending_team=m.get("def_team_name"),
            defending_team_id=m.get("def_team_id"), corner=w.corner, delivery_type=m.get("delivery_type"),
            taker=m.get("taker_name"), contact_side=side, contact_zone=m.get("contact_zone"),
            contact_player=m.get("contact_player"), horizon_s=c.H / FPS,
            n_def_scored=len(zs),
            ghost_dev_m=float(np.average(devs, weights=wts)) if len(zs) else np.nan,
            ghost_z_mean=float(np.average(zs, weights=wts)) if len(zs) else np.nan,
            ghost_z_max=float(np.max(zs)) if len(zs) else np.nan,
            exposure=expo, n_free_near_ball=n_free,
            contact_loss=1.0 if side == "attack" else 0.0 if side == "defence" else np.nan,
            outcome=_num(m.get("ev_lead_to_shot"), 0.0) + _num(m.get("ev_lead_to_goal"), 0.0),
            ev_lead_to_shot=_num(m.get("ev_lead_to_shot"), 0.0), ev_lead_to_goal=_num(m.get("ev_lead_to_goal"), 0.0),
            ev_shot_taken=_num(m.get("ev_shot_taken"), 0.0), ev_max_xthreat=_num(m.get("ev_max_xthreat"))))
    return pd.DataFrame(crow), pd.DataFrame(drow)


_COMPONENTS = {"ghost": "ghost_z_mean", "exposure": "exposure", "contact": "contact_loss", "outcome": "outcome"}


class Scorer:
    """Fit on TRAINING matches only; then `.score(ctxs)` can be applied to any other corners.

    fit():   1. out-of-fold ghost roll-outs for the training corners (each scored by a model that never saw its match)
             2. per-(role, step) deviation statistics from those roll-outs        -> defender-level ghost z
             3. mean / sd of each corner-level component from the same roll-outs  -> component z-scores
             4. final ghost model on all training matches                          -> used for unseen matches
    Nothing here uses outcomes except the (separately reported) outcome component's own standardisation."""

    def __init__(self, gcfg: GhostCfg = GhostCfg(), scfg: ScoreCfg = ScoreCfg()):
        self.gcfg, self.scfg = gcfg, scfg

    def fit(self, train_ctxs, n_splits: int = 5, seed: int = 0):
        ok = [c for c in train_ctxs if c.ok]
        self.oof = cross_fit(ok, self.gcfg, n_splits, seed)
        self.dev_stats = DevStats().fit(self.oof, self.scfg)
        raw, self.train_defenders = corner_tables(self.oof, self.dev_stats, self.scfg)
        self.comp_stats = {name: (float(raw[col].mean()), float(max(raw[col].std(ddof=0), 1e-6)))
                           for name, col in _COMPONENTS.items()}
        self.model = fit_ghost(ok, self.gcfg)
        self.train_table = self._finish(raw, ref=True)
        return self

    def _finish(self, raw, ref=False):
        s, t = self.scfg, raw.copy()
        for name, col in _COMPONENTS.items():
            mu, sd = self.comp_stats[name]
            t[f"z_{name}"] = ((t[col] - mu) / sd).fillna(0.0)           # a missing component counts as "typical"
        wsum = s.w_ghost + s.w_exposure + s.w_contact
        t["process_score"] = (s.w_ghost * t.z_ghost + s.w_exposure * t.z_exposure + s.w_contact * t.z_contact) / wsum
        t["DES"] = (1 - s.w_outcome) * t.process_score + s.w_outcome * t.z_outcome
        if ref:
            self._ref = np.sort(t.DES.to_numpy())
        t["DES_pct"] = 100 * np.searchsorted(self._ref, t.DES.to_numpy(), side="right") / len(self._ref)
        return t

    def score(self, ctxs):
        """Score unseen corners with the final model.  Returns (corner_table, defender_table, rollouts)."""
        ok = [c for c in ctxs if c.ok]
        rolls = [rollout_ctx(c, self.model, self.gcfg) for c in ok]
        raw, dtab = corner_tables(rolls, self.dev_stats, self.scfg)
        return self._finish(raw), dtab, rolls


# =====================================================================================================
# 6. validation machinery
# =====================================================================================================
def split_matches(matches: pd.DataFrame, test_frac: float = 0.3, seed: int = 7, strategy: str = "random"):
    """Hold out whole MATCHES (never corners or players: corners in a match share teams, opponents and game state).
    strategy="random": seeded random matches; "chronological": the latest matches become the test set."""
    ids = matches.sort_values("date_time").match_id.to_numpy()
    n_test = max(1, int(round(test_frac * len(ids))))
    if strategy == "chronological":
        test = ids[-n_test:]
    else:
        test = np.random.default_rng(seed).choice(ids, n_test, replace=False)
    return [int(i) for i in ids if i not in set(test)], [int(i) for i in ids if i in set(test)]


def group_folds(match_ids, n_splits: int, seed: int = 0):
    """K folds that never split a match.  Returns a list of boolean masks (True = in the held-out fold)."""
    mids = np.asarray(match_ids)
    u = np.unique(mids)
    n_splits = max(2, min(n_splits, len(u)))
    rng = np.random.default_rng(seed)
    rng.shuffle(u)
    fold_of = {m: i % n_splits for i, m in enumerate(u)}
    f = np.array([fold_of[m] for m in mids])
    return [f == k for k in range(n_splits)]


def _fit_rows(tr, mask, gcfg, kind=None):
    return make_model(gcfg, kind).fit(tr["X"][mask], tr["Y"][mask], tr["role"][mask])


def cross_fit(ctxs, gcfg: GhostCfg, n_splits: int = 5, seed: int = 0, kind: str | None = None):
    """Out-of-fold ghost roll-outs: every corner is rolled out by a model trained on OTHER matches only."""
    ok = [c for c in ctxs if c.ok]
    tr = build_training(ok, gcfg)
    mids = np.array([c.match_id for c in ok])
    out = [None] * len(ok)
    for held in group_folds(mids, n_splits, seed):
        held_matches = set(mids[held])
        model = _fit_rows(tr, ~np.isin(tr["match"], list(held_matches)), gcfg, kind)
        for i in np.flatnonzero(held):
            out[i] = rollout_ctx(ok[i], model, gcfg)
    return out


def tune_ghost(train_ctxs, gcfg: GhostCfg, grid: dict | None = None, kinds=("hier_ridge", "gbm"), n_splits: int = 4,
               seed: int = 0, scfg: ScoreCfg = ScoreCfg()):
    """Choose the model family and ridge strengths by match-grouped CV *inside the training matches*.
    Objective = mean in-scope ghost position error over all roll-out steps (what the ghost is actually used for), not
    one-step error.  Returns (best GhostCfg, results table)."""
    grid = grid or dict(alpha_pool=[3.0, 30.0, 300.0], alpha_role=[30.0, 300.0, 3000.0])
    ok = [c for c in train_ctxs if c.ok]
    tr = build_training(ok, gcfg)
    mids = np.array([c.match_id for c in ok])
    folds = group_folds(mids, n_splits, seed)
    cands = []
    for kind in kinds:
        if kind == "hier_ridge":
            cands += [(kind, dict(zip(grid, v))) for v in itertools.product(*grid.values())]
        else:
            cands.append((kind, {}))
    rows = []
    for kind, params in cands:
        g = dataclasses.replace(gcfg, model=kind, **params)
        errs = []
        for held in folds:
            model = _fit_rows(tr, ~np.isin(tr["match"], list(set(mids[held]))), g)
            for i in np.flatnonzero(held):
                r = rollout_ctx(ok[i], model, g)
                w = np.array([scfg.role_weights.get(f, 0) > 0 for f in ok[i].family])
                errs.append(np.nanmean(r.dev[1:, w]))
        rows.append(dict(model=kind, **params, cv_position_error_m=float(np.nanmean(errs))))
    res = pd.DataFrame(rows).sort_values("cv_position_error_m").reset_index(drop=True)
    best_row = res.iloc[0]
    best = dataclasses.replace(gcfg, model=best_row.model,
                               **{k: float(best_row[k]) for k in grid if k in best_row and pd.notna(best_row[k])})
    return best, res


def compare_ghost_models(train_ctxs, test_ctxs, gcfg: GhostCfg, kinds=("stationary", "const_velocity", "pooled_ridge",
                                                                      "hier_ridge", "gbm"), scfg: ScoreCfg = ScoreCfg()):
    """Fit each model on the training matches, evaluate on the HELD-OUT matches.

    Two views of skill: (a) one-step: RMSE of the predicted 0.5 s displacement from the real state; (b) roll-out: how far
    the generated ghost is from the real player after 1, 2, 3 s.  `stationary` ("he stays where he was at the kick") is the
    no-skill reference."""
    trn = [c for c in train_ctxs if c.ok]
    tst = [c for c in test_ctxs if c.ok]
    tr, te = build_training(trn, gcfg), build_training(tst, gcfg)
    summ, curves, byfam, models = [], [], [], {}
    for kind in kinds:
        m = make_model(gcfg, kind).fit(tr["X"], tr["Y"], tr["role"])
        models[kind] = m
        pred = m.predict(te["X"], te["role"])
        se = ((pred - te["Y"]) ** 2).sum(1)
        rolls = [rollout_ctx(c, m, gcfg) for c in tst]
        per_step, fam_err = {}, {}
        for r in rolls:
            inscope = np.array([scfg.role_weights.get(f, 0) > 0 for f in r.ctx.family])
            for s in range(1, r.dev.shape[0]):
                for i in np.flatnonzero(inscope):
                    if np.isfinite(r.dev[s, i]):
                        per_step.setdefault(s, []).append(r.dev[s, i])
                        fam_err.setdefault(r.ctx.family[i], []).append(r.dev[s, i])
        curve = pd.DataFrame([dict(model=kind, t_s=s * gcfg.step / FPS, mean_err_m=np.mean(v), n=len(v))
                              for s, v in sorted(per_step.items())])
        curves.append(curve)
        at = lambda t: float(curve.loc[np.isclose(curve.t_s, t), "mean_err_m"].mean()) if np.isclose(curve.t_s, t).any() else np.nan
        summ.append(dict(model=kind, onestep_rmse_m=float(np.sqrt(se.mean())), err_1s=at(1.0), err_2s=at(2.0), err_3s=at(3.0),
                         err_all_steps=float(np.mean(sum(per_step.values(), []))), test_rows=len(te["X"]), test_corners=len(tst)))
        for f, v in fam_err.items():
            byfam.append(dict(model=kind, family=f, mean_err_m=float(np.mean(v)), n=len(v)))
    summ = pd.DataFrame(summ).set_index("model")
    if "stationary" in summ.index:
        summ["skill_vs_stationary"] = 1 - summ.err_all_steps / summ.loc["stationary", "err_all_steps"]
    byfam = pd.DataFrame(byfam).pivot(index="family", columns="model", values="mean_err_m")
    return summ, pd.concat(curves, ignore_index=True), byfam, models


def auc_with_ci(y, score, groups, n_boot: int = 2000, seed: int = 0):
    """AUC of `score` for binary `y`, with a CLUSTER bootstrap over matches (corners in a match are not independent)."""
    from sklearn.metrics import roc_auc_score
    y, score, groups = np.asarray(y, float), np.asarray(score, float), np.asarray(groups)
    ok = np.isfinite(y) & np.isfinite(score)
    y, score, groups = y[ok], score[ok], groups[ok]
    if len(np.unique(y)) < 2:
        return dict(auc=np.nan, lo=np.nan, hi=np.nan, n=len(y), positives=int(y.sum()))
    point = roc_auc_score(y, score)
    rng = np.random.default_rng(seed)
    u = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in u}
    boots = []
    for _ in range(n_boot):
        pick = np.concatenate([idx[g] for g in rng.choice(u, len(u), replace=True)])
        if len(np.unique(y[pick])) == 2:
            boots.append(roc_auc_score(y[pick], score[pick]))
    lo, hi = np.percentile(boots, [2.5, 97.5]) if boots else (np.nan, np.nan)
    return dict(auc=float(point), lo=float(lo), hi=float(hi), n=len(y), positives=int(y.sum()))


def validity_table(tab: pd.DataFrame, score_cols=("z_ghost", "z_exposure", "z_contact", "process_score", "DES"),
                   outcome: str = "ev_lead_to_shot", n_boot: int = 2000, seed: int = 0):
    """Does a higher score go with a worse outcome for the defending team?  AUC for the binary outcome (0.5 = no signal),
    cluster-bootstrap 95% CI over matches, plus Spearman against the continuous xThreat of the best passing option.
    NOTE `DES` contains an outcome term, so only the process components / `process_score` are an honest test."""
    rows = []
    for c in score_cols:
        a = auc_with_ci(tab[outcome], tab[c], tab.match_id, n_boot, seed)
        x = tab[["ev_max_xthreat", c]].dropna()
        rho = spearmanr(x.ev_max_xthreat, x[c])[0] if len(x) > 5 else np.nan
        rows.append(dict(score=c, auc=a["auc"], ci_lo=a["lo"], ci_hi=a["hi"], n_corners=a["n"], positives=a["positives"],
                         spearman_vs_xthreat=rho, n_xthreat=len(x)))
    return pd.DataFrame(rows).set_index("score")


def fit_process_weights(train_table: pd.DataFrame, outcome: str = "ev_lead_to_shot", C: float = 0.3, default=None):
    """OPTIONAL data-driven alternative to the fixed weights: L2 logistic regression of the outcome on the three z-scored
    process components (non-negative part, normalised).  Fit on training matches only and judge it on the test matches."""
    from sklearn.linear_model import LogisticRegression
    X = train_table[["z_ghost", "z_exposure", "z_contact"]].to_numpy()
    y = train_table[outcome].to_numpy()
    if len(np.unique(y)) < 2:
        return default
    coef = np.clip(LogisticRegression(C=C, max_iter=1000).fit(X, y).coef_[0], 0, None)
    if coef.sum() <= 0:
        return default
    return dict(zip(("w_ghost", "w_exposure", "w_contact"), (coef / coef.sum()).round(3)))


def team_report(tab: pd.DataFrame, min_corners: int = 1) -> pd.DataFrame:
    """Corner defence by team.  With ~10 corners per team the intervals are wide; read them before reading the ranks."""
    g = tab.groupby("defending_team")
    out = g.agg(corners=("DES", "size"), DES=("DES", "mean"),
                DES_se=("DES", lambda s: s.std(ddof=1) / np.sqrt(len(s)) if len(s) > 1 else np.nan),
                ghost_z=("z_ghost", "mean"), exposure_z=("z_exposure", "mean"), contact_z=("z_contact", "mean"),
                shot_rate=("ev_lead_to_shot", "mean"), matches=("match_id", "nunique"))
    out["DES_lo"], out["DES_hi"] = out.DES - 1.96 * out.DES_se, out.DES + 1.96 * out.DES_se
    return out[out.corners >= min_corners].sort_values("DES")


# =====================================================================================================
# 7. plots
# =====================================================================================================
def plot_ghost_corner(r: GhostRollout, ax=None, table_row=None, defender_table=None):
    """One corner in the goal-end view (goal at the top, taker's side on the right).  Solid = what the defender did,
    dashed = his ghost; the dot marks the kick position.  Labels show the defender's ghost z (red = worse than typical)."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    c, w, rc = r.ctx, r.ctx.w, RCFG
    own = ax is None
    if own:
        _, ax = plt.subplots(figsize=(9, 7))
    kw = dict(fill=False, lw=1, ec="0.45")
    ax.add_patch(Rectangle((-34, 0), 68, 40, **kw))
    ax.add_patch(Rectangle((-rc.box_half_width, 0), 2 * rc.box_half_width, rc.box_depth, **kw))
    ax.add_patch(Rectangle((-rc.six_yard_half_width, 0), 2 * rc.six_yard_half_width, rc.six_yard_depth, **kw))
    ax.plot([-3.66, 3.66], [0, 0], color="k", lw=4, solid_capstyle="butt")
    kc = c.k0 + int(np.clip(w.tc_rel, 0, len(w.t_rel) - 1 - c.k0))
    seg = c.B[c.k0: kc + 1]
    ax.plot(seg[:, 1], seg[:, 0], color="k", ls=":", lw=1.2, label="ball")
    for j in c.att_idx:
        ax.scatter(*c.P[kc, j, ::-1], s=40, c="tab:red", edgecolors="w", lw=.6, zorder=3)
    zmap = {}
    if defender_table is not None:
        dt = defender_table[(defender_table.match_id == c.match_id) & (defender_table.phase_index == w.phase_index)]
        zmap = dict(zip(dt.player_id, dt.ghost_z))
    for i, j in enumerate(c.def_idx):
        z = zmap.get(int(w.pid[j]), np.nan)
        col = plt.cm.coolwarm(np.clip(0.5 + (z if np.isfinite(z) else 0) / 4, 0, 1)) if zmap else "tab:blue"
        ax.plot(r.A[:, i, 1], r.A[:, i, 0], color=col, lw=2)
        ax.plot(r.G[:, i, 1], r.G[:, i, 0], color=col, lw=1.6, ls="--", alpha=.9)
        ax.scatter(*r.A[0, i, ::-1], s=22, c=[col], zorder=4)
        ax.scatter(*r.A[-1, i, ::-1], s=40, marker="s", c=[col], edgecolors="k", lw=.5, zorder=4)
        if np.isfinite(z) and c.family[i] not in ("counter",):
            ax.annotate(f"{z:+.1f}", r.A[-1, i, ::-1], xytext=(4, 4), textcoords="offset points", fontsize=7)
    ax.set_xlim(-30, 34); ax.set_ylim(32, -2); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    t = f"match {c.match_id}  phase {w.phase_index}  {w.corner}  {w.meta.get('def_team_name') or ''} defending"
    if table_row is not None:
        t += (f"\nDES {table_row.DES:+.2f}  (ghost {table_row.z_ghost:+.2f}, exposure {table_row.z_exposure:+.2f}, "
              f"contact {table_row.z_contact:+.2f})")
    ax.set_title(t, fontsize=9)
    ax.plot([], [], "-", c="0.3", label="actual"); ax.plot([], [], "--", c="0.3", label="ghost")
    ax.legend(loc="lower left", fontsize=7)
    if own:
        plt.show()
    return ax


def plot_error_curves(curves: pd.DataFrame, ax=None):
    import matplotlib.pyplot as plt
    own = ax is None
    if own:
        _, ax = plt.subplots(figsize=(6.5, 4))
    for m, d in curves.groupby("model", sort=False):
        ax.plot(d.t_s, d.mean_err_m, marker="o", ms=3, label=m, lw=2.2 if m == "hier_ridge" else 1.2)
    ax.set_xlabel("seconds after the kick"); ax.set_ylabel("mean ghost position error (m)")
    ax.set_title("Held-out matches: ghost vs real defender"); ax.legend(fontsize=8); ax.grid(alpha=.25)
    if own:
        plt.show()
    return ax
