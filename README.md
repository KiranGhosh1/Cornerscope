# Cornerscope

Cornerscope scores how well each corner was defended, per corner, team and defender, from SkillCorner tracking and
dynamic events, shown in a user-friendly Dash app.

## How to run

You need Python 3.14, Git and [Git LFS](https://git-lfs.com). The data needs about 4 GB of disk space.
Libraries: numpy, pandas, scipy, scikit-learn, matplotlib, Plotly, Dash, nbconvert.

**1. Get the code**

```
git clone https://github.com/KiranGhosh1/Cornerscope.git
cd Cornerscope
```

**2. Install the packages**

```
python -m venv .venv
.venv\Scripts\activate           # Windows
source .venv/bin/activate        # macOS / Linux
pip install -r requirements.txt
```

**3. Download the data**

```
git lfs install
git clone https://github.com/SkillCorner/opendata.git
git -C opendata checkout 4340d274572876239c154c90bc507a9b3250a656
git -C opendata lfs pull
```

**4. Build the scores** (about 7 minutes)

```
jupyter nbconvert --to notebook --execute --inplace 03_corner_defence_score.ipynb
```

**5. Start the app**, then open http://127.0.0.1:8050

```
python corner_app.py
```

Optional: `01_corner_detection_and_roles.ipynb` shows corner detection and roles on one match;
`02_corner_ghosting.ipynb` builds and tests the ghost model. Run them the same way.

## Why corners

After watching Arsenal use and abuse corners in the 25/26 season, and my team Liverpool rely on 'hit Van Dijk and hope', I thought there must be a way to democratise assessing opponents at dead balls. Corners are among the most 'programmable' situations in football: teams rehearse routines, and defences can prepare for them. Judging a defence only on whether it conceded a shot misses most of the story. With Cornerscope I wanted to measure the process: how defenders set up, how they challenged for the ball, and how they dealt with the aftermath.

## Data

The 20 A-League 2024/25 matches in [SkillCorner opendata](https://github.com/SkillCorner/opendata), nothing else: 170
corners in the events, 141 confirmed in tracking.

## Method

**1. Corners and roles.** I found every corner in the tracking and gave each defender a role from where they stood at the kick: goal line, zonal, or man-marker if they shadowed an attacker in the second before it. Nothing after the kick is used, so roles can't "know" what happens next. Where the events name who won first contact, I trust them over tracking; that flipped 34 of 141 corners.

**2. Ghost defenders.** What would a typical defender in this role have done here? A model learns how each role moves over the next half-second, given the ball, where it's heading and the attacker being marked. I run a "ghost" from each defender's real starting spot while the real ball and attackers play out, and measure the gap (after Le et al., 2017). On unseen matches the ghost is 1.0 m off on average, against 1.7 m for standing still and 1.2 m for constant velocity.

**3. Corner Defence Score (CDS).** I split each corner into four moments, scored so higher is better:

| Part | When | What it measures |
|---|---|---|
| **O** Organisation | at the kick | danger-weighted ghost deviations, space in the usual delivery area, unmarked attackers |
| **C** Contest | first contact | won first contact minus the expected chance of winning it, from the race to the landing point |
| **D** Danger suppression | contact to end | chance the shots score, danger without a shot, pressure on the shooter |
| **R** Recovery | contact to end | how fast the ball is secured, clearance value, second balls, stepping up the line |

I weight them 0.30·O + 0.25·C + 0.30·D + 0.15·R. Each defender gets a share; team scores are adjusted for the opponent and pulled towards the league average. Full maths: [`Corner_Defence_Score_Framework.md`](Corner_Defence_Score_Framework.md).

**4. Validation.** No corner is scored by a model that saw its match. The test: do better scores go with fewer shots? (AUC, where 0.5 means no signal.) D and CDS already know whether a shot happened, so only O, C and CDS_process are fair tests.

## Results

| Score | Uses outcome? | AUC, out of fold (95% CI) | AUC, 38 corners in 6 held-out matches |
|---|---|---|---|
| O Organisation | no | 0.45 (0.34–0.58) | 0.49 |
| C Contest | no | 0.74 (0.63–0.83) | 0.64 |
| CDS_process | no | 0.60 (0.50–0.71) | 0.58 |
| CDS | yes | 0.76 (0.69–0.85) | 0.67 |

- **Winning first contact against expectation is the strongest signal**, and it holds on unseen matches.
- **Organisation at the kick does not predict shots on its own.** Leaving your usual path can be a good reaction, so O
  describes the set-up rather than grading it.
- **Team rankings are not reliable yet.** Teams have about 10 corners each; split-half reliability suggests organisation
  ranks need about 30, and the full CDS over 100.

## The app

Pick an opponent, their corners defended or taken, filter by delivery, contact zone and scheme, and compare with the league. Any corner replays frame by frame next to its CDS breakdown and defender scores.

## Limitations

- 141 corners and few goals, so intervals are wide.
- No xG in the data, so shots get a geometric proxy (swappable via `xg_fn=`).
- Broadcast tracking is least accurate in crowded boxes.
- The ghost shows what a role *usually* does, not what is *best*.
- The four weights are an expert starting point, not learned.

## Open-source potential

Any SkillCorner match with tracking and events can be scored with the fitted models, and the ghost model carries over to
free kicks and throw-ins.

- **Routine optimisation:** find which deliveries and zones beat each defensive scheme, and target an opponent's weak
  spots.
- **Player scouting:** per-defender ghost and contest scores show who holds their job and wins duels, in any league
  with SkillCorner data.
- **Odds-making:** opponent-adjusted corner danger could help price corner and set-piece goal markets.

All need larger samples than this one.

Licensed under AGPL-3.0 (`LICENSE.md`): anyone may use and modify it, but distributed or hosted versions must stay open.

## References

Le, H. M., Carr, P., Yue, Y. & Lucey, P. (2017). *Data-Driven Ghosting using Deep Imitation Learning*. MIT Sloan Sports
Analytics Conference.
