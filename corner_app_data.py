"""
corner_app_data.py
==================
Data layer for the Dash corner-scouting app (corner_app.py).

Joins three things that already exist in the project:
  * outputs_corners/cds_corners.csv    one row per corner, Corner Defence Score (CDS) and its parts
  * outputs_corners/cds_defenders.csv  one row per defender per corner (player-level CDS)
  * cache_corners_15s/*.pkl            CornerWindow tracking (-1.5 s .. +15 s around the kick, 10 Hz)

Every coordinate stays in the pipeline's *corner frame* (see corner_pipeline.corner_frame):
  d = metres from the attacked goal line, y = lateral metres, +ve = corner-taker's side.
That frame mirrors left-flag corners onto the right. For display, multiply y by screen_sign(side) to get
the true view (goal at the top, attackers facing it, left corners on the left).
"""
from __future__ import annotations

import glob
import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

import corner_pipeline as cp  # noqa: F401  (needed so the pickled CornerWindow objects can be loaded)

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs_corners"
CACHE = ROOT / "cache_corners_15s"

ZONE_LABELS = {
    "near_post": "Near post",
    "six_yard_central": "Six-yard central",
    "far_post": "Far post",
    "penalty_spot": "Penalty spot",
    "box_edge_near": "Box edge (near)",
    "box_edge_far": "Box edge (far)",
    "outside_box": "Outside box",
    "unknown": "Unknown",
}
ZONE_ORDER = list(ZONE_LABELS)

ROLE_LABELS = {
    "goalkeeper": "Goalkeeper", "man_marker": "Man marker", "zonal_penalty_spot": "Zonal – penalty spot",
    "zonal_six_yard": "Zonal – six yard", "zonal_near_post": "Zonal – near post", "zonal_far_post": "Zonal – far post",
    "zonal_box_edge": "Zonal – box edge", "edge_of_box_cover": "Edge-of-box cover",
    "goal_line_near_post": "Goal line – near post", "goal_line_central": "Goal line – central",
    "goal_line_far_post": "Goal line – far post", "short_corner_defender": "Short-corner defender",
    "counter_cover": "Counter cover",
}


def corner_side(corner: str) -> str:
    """Side of the pitch the corner is taken from, as seen by the attacking team facing goal.
    TR / BL -> left flag, TL / BR -> right flag (T = +y touchline, R = attacking the +x goal)."""
    return "Left" if corner in ("TR", "BL") else "Right"


def screen_sign(side: str) -> float:
    """Factor that turns corner-frame y into the true lateral screen position (undoes the mirroring)."""
    return 1.0 if side == "Right" else -1.0


def outcome_of(row) -> str:
    if bool(row.goal):
        return "Goal"
    if bool(row.shot):
        return "Shot"
    return "No shot"


@dataclass
class CornerData:
    corners: pd.DataFrame
    defenders: pd.DataFrame
    windows: dict = field(repr=False)       # (match_id, phase_index) -> CornerWindow
    matches: dict = field(repr=False)       # match_id -> info dict

    @property
    def teams(self):
        return sorted(set(self.corners.defending_team) | set(self.corners.attacking_team))


def load(root: Path = ROOT) -> CornerData:
    if not (root / "outputs_corners" / "cds_corners.csv").is_file() or not any((root / "cache_corners_15s").glob("match_*.pkl")):
        raise SystemExit("Scores not found. Run 03_corner_defence_score.ipynb first (see README.md, step 3).")
    c = pd.read_csv(root / "outputs_corners" / "cds_corners.csv")
    dfn = pd.read_csv(root / "outputs_corners" / "cds_defenders.csv")

    windows, matches = {}, {}
    for f in sorted(glob.glob(str(root / "cache_corners_15s" / "match_*.pkl"))):
        with open(f, "rb") as fh:
            mr = pickle.load(fh)
        matches[mr.info["match_id"]] = mr.info
        for w in mr.windows:
            windows[w.key] = w

    c["key"] = c.match_id.astype(str) + "_" + c.phase_index.astype(str)
    c["zone"] = cp.zone_of(c.contact_d.to_numpy(float), c.contact_y.to_numpy(float))
    c["zone_label"] = c.zone.map(ZONE_LABELS)
    c["side"] = c.corner.map(corner_side)
    c["contact_x"] = c.contact_y * c.side.map(screen_sign)      # true left/right, for drawing only
    c["outcome"] = c.apply(outcome_of, axis=1)
    c["first_contact"] = c.contact_side.map({"attack": "Attack", "defence": "Defence"}).fillna("Unclear")
    c["date"] = c.match_id.map(lambda m: str(matches.get(m, {}).get("date_time", ""))[:10])
    c["fixture"] = c.match_id.map(
        lambda m: f"{matches[m]['home_team']} {matches[m]['score']} {matches[m]['away_team']}" if m in matches else str(m))
    c["minute"] = c.time_start.map(_minute)
    c = c.sort_values(["date", "match_id", "minute"]).reset_index(drop=True)

    dfn["key"] = dfn.match_id.astype(str) + "_" + dfn.phase_index.astype(str)
    dfn["role_label"] = dfn.setup_role.map(ROLE_LABELS).fillna(dfn.setup_role)
    return CornerData(corners=c, defenders=dfn, windows=windows, matches=matches)


def player_averages(data: CornerData) -> pd.DataFrame:
    """Average player CDS over every defensive corner, one row per player per team.
    `ranked` marks players scored in at least a third of their team's corners (and never fewer than 3),
    so one good or bad corner cannot decide who is best or worst."""
    p = data.defenders.dropna(subset=["CDS_player"])
    out = (p.groupby(["defending_team", "player_id"])
            .agg(player=("player_name", "first"), corners=("CDS_player", "size"), avg=("CDS_player", "mean"))
            .reset_index())
    need = np.ceil(data.corners.defending_team.value_counts() / 3).clip(lower=3)
    out["ranked"] = out.corners >= out.defending_team.map(need)
    return out


def team_averages(data: CornerData) -> pd.DataFrame:
    """Average of every scoring metric over each team's defensive corners, plus a "League" row over all corners."""
    c = data.corners.assign(fc_won=data.corners.contact_side.map({"defence": 1.0, "attack": 0.0}))
    cols = ["CDS_100", "O", "C", "D", "R", "CDS_process", "CDS_outcome", "fc_won", "p_hat", "t_contact_s", "n_shots",
            "goal", "xg_seq", "t_secure_s", "DEC_shots_prevented", "exposure_kick", "unmarked_threat", "luck",
            "n_atk_box", "n_def_box"]
    out = c.groupby("defending_team")[cols].mean()
    out.loc["League"] = c[cols].mean()
    return out


def _minute(ts) -> int:
    try:
        m, _ = str(ts).split(":")
        return int(m) + 1
    except ValueError:
        return 0


def window_for(data: CornerData, key: str):
    m, p = key.split("_")
    return data.windows.get((int(m), int(p)))


if __name__ == "__main__":
    d = load()
    print(len(d.corners), "corners,", len(d.windows), "windows,", len(d.matches), "matches")
    print(d.corners[["key", "fixture", "minute", "defending_team", "zone", "side", "outcome", "CDS_100"]].head())
