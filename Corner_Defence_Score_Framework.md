# Corner Defence Score (CDS): Framework, Formulation and Research Design

*Builds on the existing pre-delivery ghosting model (`corner_ghosting.py`) and its outputs (`ghost_z`, `mean_dev_m`, `end_dev_m`, `exposure`, `n_free_near_ball`, `contact_loss`, `DES`).*

---

## 0. Design principles

1. **Phases.** A corner is a short sequence with four defensive phases: *set-up → delivery/contest → shot threat → recovery*. Each phase gets its own score, so a failure can be traced to where it happened.
2. **Process and outcome are kept apart.** Good organisation that still concedes a header, and poor organisation that is "saved" by a weak delivery, are both normal. The CDS reports a **process score** (what the defence controlled) and an **outcome score** (what happened). The gap between them is treated as **luck**.
3. **Compare against an expected value.** Wherever possible a component is scored as *actual − expected given the situation*. This takes out delivery quality, taker quality and attacker quality, which the defence does not control.
4. **Same units at every level.** Team and player scores are built from the same per-corner quantities, so they always add up.
5. **Two versions.** Version A (Sections 1–3) is a transparent weighted index that can be used now. Version B (Section 4) is an expected-concession (EC) model that expresses everything as *goals prevented*. Version A is the scaffold that Version B grows out of.

### Sequence definition (applies to all components)

| Symbol | Moment | Operational definition |
|---|---|---|
| $t_0$ | Set-up start | Ball stationary at the corner arc and taker within 2 m (or $t_k - 3$ s) |
| $t_k$ | Kick | Ball-speed spike (`detect_corners`) |
| $t_c$ | First contact | First player within reach of the ball after $t_k$ (`find_first_contact`), or a GK claim |
| $t_e$ | Sequence end | The first of: defending team has **controlled possession** (≥ 2 consecutive actions, or ball carried/passed beyond 35 m from its own goal); ball out of play; foul; goal; $t_k + T_{max}$ with $T_{max} = 15$ s |

Short corners: $t_c$ is the first ball entry into the box, or the second-delivery kick. If the ball never enters the box, the contest component is set to *not applicable* (see weight renormalisation, §2.5).

---

## 1. Framework design

| Component | Phase | What it measures | Why include it | Link to defensive success |
|---|---|---|---|---|
| **O: Organisation** | $[t_0, t_k]$ | How far defenders are from the ghost (optimal or reference) state, weighted by how dangerous each deviation is, plus how much of the likely delivery space the structure leaves open | It is the part of the corner coaches control most directly, it is repeatable, and the ghosting model measures it already | Poor organisation raises the chance that attackers win first contact and get free headers. Its effect mostly runs *through* C and D, which matters for weighting (§3) |
| **C: Contest** | $[t_k, t_c + 1\text{s}]$ | Whether the defence won the first contact compared with what the delivery and positions predicted, and how hard it contested when it lost | First contact is the single most decisive event in a corner. Scoring it against expectation keeps an unstoppable delivery from counting as a defensive failure | Winning first contact almost ends the threat. A contested lost header is much less dangerous than a free one |
| **D: Danger suppression** | $[t_c, t_e]$ | Chance quality conceded: unblocked shot xG, shot pressure, blocks, and dangerous ball states that did not lead to a shot | This is the result closest to conceding while still being much less noisy than goals | This is concession, expressed in probability terms |
| **R: Recovery** | $[t_c, t_e]$ | Clearance quality, second-ball wins, time to secure possession, and how quickly the line reorganises and steps out | Many goals from corners come from second phases. A defence that clears to the edge of the box and loses the second ball has not finished defending | It shortens the time attackers have to create a second chance and moves the ball away from the high-xG zones |

**Goalkeeper shot-stopping** ($\text{PSxG} - \text{goals}$) is reported as a **separate GK component**. It is not part of the outfield CDS, because it measures something different and is very noisy. GK *claims and punches* are part of **C**.

**Process vs outcome.**

$$\text{CDS}^{\text{proc}} = f(O, C), \qquad \text{CDS}^{\text{out}} = f(D, R), \qquad \text{Luck}_i = \tilde D_i - \mathbb{E}[\tilde D_i \mid \tilde O_i, \tilde C_i]$$

This gives the four-quadrant view coaches can read directly:

| | Good outcome | Bad outcome |
|---|---|---|
| **Good process** | Controlled | Unlucky / opponent quality |
| **Bad process** | **Survived (warning sign)** | Deserved failure |

The *Survived* cell answers Objective 3 directly: those corners show up as problems even though nothing was conceded.

---

## 2. Mathematical formulation

### 2.1 Notation

| Symbol | Meaning |
|---|---|
| $i$ | Corner index; $T(i)$ the defending team, $A(i)$ the attacking team |
| $j \in \mathcal{J}_i$ | Defenders in corner $i$ (outfield plus GK $g$) |
| $a \in \mathcal{A}_i$ | Attackers in or near the box at $t_k$ |
| $r(j)$ | Set-up role of $j$ (`setup_role`: zonal, man-marker, near-post, GK, edge, …) |
| $e_{ij}(t)$ | Ghosting error for defender $j$ at time $t$ (your model output; higher is worse) |
| $\mu_r, \sigma_r$ | League mean and SD of the role-specific error (role standardisation) |
| $\pi_{ij}$ | **Threat weight** of $j$'s responsibility (see below) |
| $p_i(z)$ | *Prior* delivery-target density over box zones $z$, given taker foot, side, in/out-swing and the attacking team's tendencies. It is **not** the actual delivery |
| $\tau^{D}_i(z), \tau^{A}_i(z)$ | Minimum time-to-arrive at zone $z$ for any defender / attacker, from positions and velocities at $t_k$ |
| $\text{xG}_s$ | Pre-shot xG of shot $s$; $\text{PSxG}_s$ post-shot xG |
| $\sigma(\cdot)$ | Logistic function |
| $\tilde X$ | Component $X$ standardised to league mean 0 and SD 1 (within delivery-type strata) |

**Threat weight $\pi_{ij}$.** For a man-marker, $\pi_{ij} = q_a$, the threat of the assigned attacker: their prior xG per corner, shrunk, or a proxy such as aerial-duel win rate and distance to goal at $t_k$. For a zonal defender, $\pi_{ij} = \sum_{z \in Z_j} p_i(z)\,\text{xG}^{\text{zone}}(z)$, the expected danger flowing into the zone they cover. Normalise so that $\sum_j \pi_{ij} = 1$.

### 2.2 Organisation score $O$

**Individual.** Time-weighted error that counts the moments closest to the kick most heavily:

$$\bar e_{ij} = \frac{\int_{t_0}^{t_k} \kappa(t)\, e_{ij}(t)\, dt}{\int_{t_0}^{t_k} \kappa(t)\, dt}, \qquad \kappa(t) = 2^{-(t_k - t)/h}, \; h = 1\text{ s}$$

$$z_{ij} = \frac{\bar e_{ij} - \mu_{r(j)}}{\sigma_{r(j)}}, \qquad o_{ij} = -z_{ij}$$

(Your existing `ghost_z` is close to $z_{ij}$ already. The kernel $\kappa$ adds the "error at the moment that matters" weighting, which `end_dev_m` approximates.)

**Team, per corner.**

$$O_i = -\Big[\lambda_1 \underbrace{\sum_{j} \pi_{ij}\, z_{ij}}_{\text{danger-weighted ghost error}} \;+\; \lambda_2 \underbrace{\sum_{z} p_i(z)\, \sigma\!\Big(\frac{\tau^{D}_i(z) - \tau^{A}_i(z)}{s}\Big)}_{\Xi_i:\ \text{exposure}} \;+\; \lambda_3 \underbrace{\sum_{a \in \mathcal{A}_i} q_a\, \mathbb{1}[a \text{ unmarked at } t_k]}_{U_i:\ \text{free dangerous attackers}}\Big]$$

- $\Xi_i$ is the probability that the attacking team gets to the *likely* delivery space first. Because it uses the prior $p_i(z)$ and not the realised delivery, $O$ stays purely pre-delivery. It is the expected-delivery version of your current `exposure`.
- "Unmarked" means no defender within $r = 1.5$ m **and** no defender with a smaller arrival time to the attacker's predicted path. This is the threat-weighted version of `n_free_near_ball`.
- Defaults: $(\lambda_1, \lambda_2, \lambda_3) = (0.5, 0.3, 0.2)$, with $s = 0.15$ s.

Then $\tilde O_i$ is $O_i$ standardised.

### 2.3 Contest score $C$

First-contact model: $\hat p_i = P(\text{defending team wins first contact} \mid \text{delivery trajectory, landing point, flight time}, \tau^D, \tau^A \text{ at the landing point}, \text{context})$. Fit it as a logistic or GBM classifier with grouped cross-validation by match. A GK claim or punch counts as a defensive win.

$$C_i = \underbrace{\big(W_i - \hat p_i\big)}_{\text{first-contact over-performance}} \;+\; \eta_1 (1 - W_i)\,\big(P_i - \bar P\big) \;+\; \eta_2 \sum_{d \in \mathcal{D}_i} \big(y_d - \hat p_d\big)$$

- $W_i = \mathbb{1}[\text{defence wins first contact}]$ (your `contact_loss` is $1 - W_i$).
- $P_i = \exp(-d^{\min}_i / \delta)$ is the **contest pressure** when the attacker won: $d^{\min}$ is the nearest defender's distance at $t_c$, with $\delta = 1$ m. A lost header with a defender on the attacker's back scores far better than a free one.
- $\mathcal{D}_i$ is the set of aerial and ground duels in $[t_k, t_c + 1\text{s}]$. $y_d$ is the duel outcome and $\hat p_d$ is the duel-win expectation from body orientation, run-up speed, arrival order and any height proxy.
- Defaults: $\eta_1 = 0.5$, $\eta_2 = 0.3$.
- **GK decision term** (inside C): $-\mathbb{1}[\text{GK came and missed the ball}]$.

**Individual.** Assign the contest to the *responsible* defender $j^*$: the marker of the contacting attacker, or the zone owner of the landing point. If neither applies, use the defender with the smallest $\tau$ to the landing point.

$$c_{ij} = \mathbb{1}[j = j^*]\Big[(W_i - \hat p_i) + \eta_1 (1-W_i)(P_{ij} - \bar P)\Big] + \eta_2 \sum_{d \ni j} (y_d - \hat p_d)$$

### 2.4 Danger suppression score $D$

Treat shots in the sequence as dependent, so rebounds are not double-counted. Count only shots that were not blocked by an outfield defender:

$$G_i = 1 - \prod_{s \in \mathcal{S}^{\text{unblk}}_i} (1 - \text{xG}_s)$$

$$D_i = -\Big[\, G_i \;+\; \nu\, \Theta_i\, \mathbb{1}[\mathcal{S}_i = \varnothing] \,\Big] \;+\; \gamma \sum_{s \in \mathcal{S}_i} \big(\text{xG}^{\,\text{no-pressure}}_s - \text{xG}_s\big)$$

- $\Theta_i = \max_{t \in [t_c, t_e]} V(\text{ball state}_t)$ is the most dangerous ball state reached **without** a shot (xT, or the EC model of §4; your `ev_max_xthreat`). It penalises dangerous sequences that happened not to produce a shot. Default $\nu = 0.5$.
- The last term credits **shot pressure**: the xG reduction caused by defenders, obtained by re-scoring each shot with its defender-pressure features set to "none". Default $\gamma = 1$. This requires an xG model with pressure features. If you do not have one, set $\gamma = 0$.
- Blocked shots add nothing to $G_i$, so the block is credited as full suppression. At player level, the blocker receives $\text{xG}_s$ (§2.6).

**GK component (separate):** $K_i = \sum_{s \in \text{on target}} \big(\text{PSxG}_s - \mathbb{1}[\text{goal}_s]\big)$.

### 2.5 Recovery score $R$

$$R_i = \rho_1\, \underbrace{\mathbb{1}[\text{secured}]\, e^{-(t_{\text{reg}} - t_c)/\tau_R}}_{\text{speed of securing possession}} \;+\; \rho_2\, \underbrace{\frac{1}{|\mathcal{K}_i|}\sum_{k \in \mathcal{K}_i} \big(V_{\text{before}}(k) - V_{\text{after}}(k)\big)}_{\text{clearance value}} \;+\; \rho_3\, \underbrace{(SB_i - \widehat{SB}_i)}_{\text{second balls vs expected}} \;-\; \rho_4\, \underbrace{\tilde L_i}_{\text{reorganisation lag}}$$

- $\mathcal{K}_i$ is the set of clearances, headed clearances, interceptions and punches. $V$ is attacking threat (xT now, EC in §4). A clearance to the corner flag or out of play scores higher than a central header that drops to the edge of the box.
- $SB_i$ is the share of second balls won (the first loose ball after each clearance or contact). $\widehat{SB}_i$ is its expectation from ball landing point and player arrival times.
- $L_i$ is the time from clearance until the deepest outfield line crosses the 16.5 m line, *or* the post-clearance ghost error. Your ghosting model can be **re-run in the recovery phase**, trained on "ball cleared" situations, to give a ghost for line step-up.
- Defaults: $\tau_R = 4$ s, and $\rho = (0.35, 0.35, 0.2, 0.1)$.
- Shots in the second phase are already counted in $D$. Do not count them again in $R$.

### 2.6 Overall CDS

**Corner level (team).** With $\mathcal{K}_i \subseteq \{O, C, D, R\}$ the components that apply to corner $i$:

$$\text{CDS}_i = \frac{\sum_{k \in \mathcal{K}_i} w_k \tilde X_{ik}}{\sum_{k \in \mathcal{K}_i} w_k}, \qquad \text{CDS}^{100}_i = 100 \cdot \Phi\big(\text{CDS}_i / \text{sd}(\text{CDS})\big)$$

($\Phi$ is the normal CDF, giving a 0–100 percentile-style scale like your `DES_pct`.)

**Team level.** Use a shrunk mean adjusted for opponents. Fit a mixed model:

$$\text{CDS}_i = \mu + u_{T(i)} + v_{A(i)} + \mathbf{x}_i^\top \beta + \varepsilon_i, \quad u_T \sim \mathcal{N}(0, \sigma_u^2),\ v_A \sim \mathcal{N}(0, \sigma_v^2)$$

Here $\mathbf{x}_i$ holds context (game state, home/away, delivery type) and $v_A$ is the attacking team's set-piece strength. **The team CDS is the BLUP $\hat u_T$**, reported with its credible interval. The simple version is the empirical-Bayes mean $\frac{n_T \bar X_T}{n_T + \sigma^2_\varepsilon/\sigma^2_u}$.

**Player level.** Only individually attributable parts go in, scaled by how responsible the player was:

$$\text{CDS}_{ij} = w_O\, \tilde o_{ij} + w_C\, \tilde c_{ij} + w_R\, \tilde r_{ij} + w_D\, \tilde d_{ij}, \qquad d_{ij} = \sum_{s} \big[\mathbb{1}[j \text{ blocked } s]\,\text{xG}_s - \omega_{sj}\, \text{xG}_s\, \mathbb{1}[s \text{ unblocked}]\big]$$

$\omega_{sj}$ is $j$'s responsibility share for the shooter or zone: the marker gets 0.6, the zone owner 0.4, and the share is split equally when the assignment is ambiguous. For the season, average $\text{CDS}_{ij}$ over the corners player $j$ took part in and apply the same shrinkage. $r_{ij}$ is the player's own clearance value plus second-ball wins.

---

## 3. Weighting strategy

### 3.1 Initial weights (expert prior)

$$\text{CDS} = 0.30\,\tilde O + 0.25\,\tilde C + 0.30\,\tilde D + 0.15\,\tilde R$$

| Weight | Reasoning |
|---|---|
| $w_O = 0.30$ | Organisation is the most **repeatable** component (highest split-half reliability is expected) and the one most directly coachable. Much of its effect on concession runs through C and D, so a regression would under-state it (see mediation below) |
| $w_C = 0.25$ | First contact is the main turning point of a corner. Scoring it against expectation keeps it fair to defences facing elite deliveries, but individual contests are still noisy events |
| $w_D = 0.30$ | Closest to the actual objective (not conceding), but noisy at corner level because most corners have no shot |
| $w_R = 0.15$ | Second phases matter, but less concession flows through recovery per corner, and its measurement depends most on event-data quality |

Publish two derived views as well: **process** ($w_D = w_R = 0$) for coaching, and **outcome** ($w_O = w_C = 0$) for results reporting.

### 3.2 Learning weights from historical data

Your existing `fit_process_weights` (logistic regression on `ev_lead_to_shot`) is a starting point. The methods below fix two problems with it: **circularity** (D already contains xG) and **mediation** (O works through C).

1. **Path model / structural equation model (recommended first).**
   $$C = a_1 O + \epsilon_C,\quad D = b_1 O + b_2 C + \epsilon_D,\quad R = c_1 C + \epsilon_R,\quad Y = d_1 D + d_2 R + \epsilon_Y$$
   Here $Y$ is a future or held-out concession measure. Set each weight in proportion to the **total effect** of that component on $Y$; for O this is $b_1 d_1 + a_1 b_2 d_1 + a_1 c_1 d_2$. Without this step, O gets almost no weight even when it causes most of the downstream failures.

2. **Predictive-validity optimisation (the best target).** Choose weights on the simplex so that a team's CDS on one set of corners predicts its xG conceded per corner on a *disjoint, later* set:
   $$w^\star = \arg\max_{w \in \Delta^3} \operatorname{corr}_T\!\Big(\textstyle\sum_k w_k \bar X^{(A)}_{Tk},\ \bar Y^{(B)}_{T}\Big)$$
   Use rolling time splits, with A = first half of the season and B = second half. This rewards components that are both relevant *and* stable. If components are roughly independent, the optimum has $w_k \propto \beta_k \cdot \text{reliability}_k$.

3. **Corner-level regression with the circularity removed.** Regress sequence $G_i$ (or $\Sigma\text{xG}$) on $\tilde O, \tilde C, \tilde R$ only, using Tweedie or logistic regression with grouped CV by match. Fix $w_D$ separately by its reliability.

4. **Bayesian shrinkage to the expert prior.** $w \sim \text{Dirichlet}(\alpha\, w_0)$, with the likelihood coming from approach 2. $\alpha$ controls how strongly the expert prior holds. This is the right choice for the current sample size (§6.3).

5. **Coach-aligned weights (Bradley–Terry).** Show analysts pairs of corner clips and ask which was defended better. Fit $P(a \succ b) = \sigma\big(w^\top(\tilde X_a - \tilde X_b)\big)$. Comparing the *coach-aligned* weights with the *predictive* weights is a useful research finding in its own right: it shows what coaches value that does not predict concession, and the reverse.

Always report weights with bootstrap confidence intervals, resampling **matches**, not corners.

---

## 4. Advanced version: expected-concession (EC) value framework

### 4.1 Definition

A corner state $s_t$ is: ball position and velocity, with estimated height from trajectory physics; all player positions and velocities; roles and inferred assignments; ghost deviations; and context $c$ (score, minute, teams, taker foot, side).

$$\text{EC}(s_t) = P\big(\text{goal conceded before } t_e \mid s_t\big)$$

Goals are too rare (about 2–3% of corners) to use as the training label directly. Use the **xG-smoothed target**

$$Y_t = 1 - \prod_{s:\, t_s > t} (1 - \text{xG}_s)$$

which has the same expectation as the goal label under a calibrated xG model and much lower variance. Factorising it helps calibration and interpretation:

$$\text{EC}(s_t) = P(\text{shot} \mid s_t) \cdot \mathbb{E}[\text{xG} \mid \text{shot}, s_t]$$

**Model.** A gradient-boosted model on hand-built features works at moderate data sizes. A graph neural network over players (nodes = players, edges = proximity or marking pairs, as in the TacticAI work on corners) works better at large scale. Calibrate with isotonic regression, evaluate with log-loss and Brier score, and use grouped CV by match.

### 4.2 Keyframes and telescoping attribution

Evaluate EC at $s_0$ (context only), $s_k$ (kick), $s_d$ (delivery: ball flight known, around 0.3 s after the kick), $s_c$ (first contact), then after every on-ball action $a_1, \dots, a_n$, and finally at the terminal state. At the terminal state EC equals $\mathbb{1}[\text{goal}]$, or $\Sigma\text{xG}$ for the smoothed version.

The sum telescopes, so every change in concession probability is assigned exactly once:

$$\mathbb{1}[\text{goal}_i] - \text{EC}_0 = \underbrace{(\text{EC}_k - \text{EC}_0)}_{\Delta_{\text{org}}:\ \text{defence}} + \underbrace{(\text{EC}_d - \text{EC}_k)}_{\Delta_{\text{del}}:\ \text{taker}} + \underbrace{(\text{EC}_c - \text{EC}_d)}_{\Delta_{\text{con}}:\ \text{duel}} + \sum_{m=1}^{n} \underbrace{(\text{EC}_{a_m} - \text{EC}_{a_{m-1}})}_{\Delta_{a_m}:\ \text{actor's team}} + \underbrace{(\mathbb{1}[\text{goal}] - \text{EC}_{\text{shot}})}_{\Delta_{\text{fin}}:\ \text{finishing / GK}}$$

**Defensive EC added**, in goals prevented per corner (positive is good):

$$\text{DEC}_i = -\Big[\Delta_{\text{org}} + \Delta_{\text{con}} + \sum_{m:\, a_m \in \text{def}} \Delta_{a_m} + \sum_{m:\, a_m \in \text{att}} \Delta^{\text{off-ball def}}_{a_m}\Big]$$

$\Delta_{\text{del}}$ goes to the **taker**, not the defence: a great delivery should not count against the defenders. $\Delta_{\text{fin}}$ splits into $(\text{PSxG} - \text{xG})$ for the shooter and $(\mathbb{1}[\text{goal}] - \text{PSxG})$ for the GK.

This maps directly onto Version A:

| Version A | EC equivalent |
|---|---|
| O | $-\Delta_{\text{org}}$ |
| C | $-\Delta_{\text{con}}$ (defensive share) |
| D | $-\sum$ defensive actions and off-ball pressure from $t_c$ until a shot, plus blocks |
| R | $-\sum$ clearance, interception and second-ball actions until $t_e$ |

A season total of DEC is **goals prevented compared with an average defence**, which is the interpretable headline number for coaches.

$\text{EC}_{\text{added}} = \text{EC}_{\text{after}} - \text{EC}_{\text{before}}$ for a single action is exactly $\Delta_{a_m}$ above. Defensive actions usually have a negative $\text{EC}_{\text{added}}$, so they are reported with the sign flipped.

### 4.3 The ghosting model as the initial state value

Three ways to use it, in increasing order of ambition:

1. **As features (do this first, with small data).** Enter the danger-weighted ghost error, exposure and free attackers as covariates in an EC model at the kick:
   $$\text{EC}_k \approx \sigma\big(\beta_0 + \beta_1 \textstyle\sum_j \pi_{ij} z_{ij} + \beta_2 \Xi_i + \beta_3 U_i + \mathbf{c}_i^\top\gamma\big)$$
   This is a calibrated mapping from your ghost output to concession probability, and it already turns O into probability units.

2. **As the counterfactual baseline (the key idea).** Move every defender to their ghost position at $t_k$ and evaluate the EC model:
   $$V_0^{\text{ghost}} = \text{EC}\big(s_k^{\text{ghost}}\big), \qquad \Delta_{\text{org}}^{\text{ghost}} = \text{EC}(s_k^{\text{actual}}) - \text{EC}(s_k^{\text{ghost}})$$
   $V_0^{\text{ghost}}$ is the **initial state value of the corner**: the concession probability the attack would face against a correctly organised defence. Everything later is measured from this baseline. The organisation cost is then in goals, so a 2 m error at the far post and a 2 m error at the edge of the box are no longer treated as equal.

3. **Player attribution by Shapley value over ghost substitutions.** Let $s_k^{S}$ be the kick state with the defenders in $S$ moved to their ghosts. Then
   $$\phi_j = \sum_{S \subseteq \mathcal{J}\setminus\{j\}} \frac{|S|!\,(n-|S|-1)!}{n!}\Big[\text{EC}(s_k^{S}) - \text{EC}(s_k^{S \cup \{j\}})\Big], \qquad \sum_j \phi_j = \text{EC}(s_k^{\text{actual}}) - \text{EC}(s_k^{\text{ghost}})$$
   With $n \approx 10$ that is 1,024 model evaluations per corner, which is cheap with a GBM; use KernelSHAP for GNNs. The same machinery separates individual from system error (§6.5).

**Off-ball movement after the kick.** Your 10 Hz ghost rollouts (`ghost_trajectories`) let you repeat the substitution at every frame in $[t_k, t_e]$. Evaluating $\text{EC}(s_t^{\text{actual}}) - \text{EC}(s_t^{\text{ghost}})$ over time gives an **EC timeline** per corner, one of the most effective visuals for coaches: one line for actual EC, one for ghost EC, and the shaded gap is the cost of the defence's movement.

**Caveat.** Substituting ghosts assumes attackers would not react. Report it as a *ceteris-paribus* counterfactual, not a causal effect.

---

## 5. Validation

Every test should resample **by match**, as your `auc_with_ci` already does, and use out-of-sample predictions.

| Target | Test | Expected result if CDS is valid |
|---|---|---|
| **Goals conceded** | Corner level: AUC and log-loss of $\text{EC}_k$ / CDS for goal vs no goal. Team level: Spearman correlation of team CDS with goals conceded from corners per corner faced | Modest but positive. Goals are rare, so a weak correlation is **not** evidence against the metric. Use goals as a sanity check, not as the main criterion |
| **xG conceded** | Out-of-sample correlation of $\text{CDS}^{\text{proc}}$ (O and C only, which avoids circularity) with sequence $\Sigma$xG. Calibration plot of EC deciles against observed xG | Clear monotone relationship. This is the main validity test at corner level |
| **Post-shot xG** | Discriminant check: outfield CDS should relate to **xG** (chance quality) but *not* to $\text{goals} - \text{PSxG}$ (finishing and GK luck) | Near-zero correlation with the luck terms. If it is not near zero, the metric is picking up noise |
| **Future performance** | (a) Split-half reliability on odd/even corners, corrected with Spearman–Brown. (b) Year-on-year or half-season stability. (c) **Incremental prediction:** does CDS in period A predict xGA per corner in period B better than xGA or goals conceded in period A do? | This is the decisive test. A good process metric should beat raw outcomes at predicting future outcomes, as xG beats goals |
| **Team ranking** | Kendall's τ against the league table of set-piece xGA per corner, and against an expert or analyst ranking. Bootstrap **rank intervals** for every team | Reasonable agreement, with honest overlapping intervals shown |
| **Construct / face validity** | Coaches blind-review clips from the top and bottom deciles and score them 1–5. Report inter-rater ICC and correlation with CDS | Coaches agree with extreme cases. Disagreements show what the metric misses |
| **Component ablation** | Drop each of O, C, D and R in turn and measure the loss in future-xGA prediction | Each component adds information, or else it is removed or merged |
| **Robustness** | Swap the ghost model (stationary, constant-velocity, hierarchical ridge, GBM; you already run `compare_ghost_models`), change $T_{max}$, the shrinkage $h$, and the sequence-end rule | Team rankings stable (τ > 0.8 across specifications) |
| **Negative controls** | Permute defending-team labels within matchweek. Correlate CDS with unrelated variables (e.g. throw-ins won) | Team variance collapses under permutation. No spurious correlations |

**Signal-to-noise.** Fit the mixed model of §2.6 for each component and report $\text{ICC} = \sigma_u^2 / (\sigma_u^2 + \sigma_\varepsilon^2)$. This single number tells you how many corners you need (§6.3).

---

## 6. Research considerations

### 6.1 Potential biases

- **What the ghost represents.** A ghost trained on league data learns *average* behaviour. "Deviation from the ghost" then means "different from typical", not "wrong". Teams with unusual systems (pure zonal, or a large goal-line block) may be penalised for a choice rather than an error. Mitigations: condition the ghost on the inferred system (zonal, man or hybrid) and on role, as `HierRidge` partly does. Calibrate ghost error against EC (§4.3) so that only deviations that *raise concession* count. Describe the ghost as "optimal" only if it was trained on, or re-weighted towards, low-concession corners.
- **Delivery choice is endogenous.** Good organisation pushes takers to deliver to less dangerous areas. Scoring C only on the realised delivery misses that deterrent effect. Using the *prior* delivery density $p_i(z)$ in O partly solves this, and the EC chain makes it explicit ($\Delta_{\text{del}}$ is smaller against well-organised defences).
- **Opponent quality.** Attacking set-piece strength (aerial players, taker quality) varies a lot between teams. Include opponent random effects $v_A$ and the delivery-adjusted expectations ($\hat p_i$, $\widehat{SB}_i$).
- **Inferred assignments.** Errors in assigning marking responsibility put the blame on the wrong player. Carry a confidence value for each assignment, and put low-confidence cases into "system" rather than "individual".
- **Tracking quality.** Broadcast-derived tracking (SkillCorner) extrapolates players who are off camera, which happens often at corners because of close-ups. Ball height is not observed. Mask or down-weight extrapolated frames, and estimate ball height from flight physics.
- **Physical confounding.** Height and aerial ability are not in the data. C partly measures squad physique, not defending. Report this, or add an aerial-strength prior from duel history.
- **Game state.** Score, minute, fatigue and substitutions change set-up behaviour. Include them in $\mathbf{x}_i$.
- **Post-treatment conditioning.** Do not compare D across corners *conditional on* first contact: that conditions on an outcome of C. The telescoping EC chain avoids this by construction.
- **xG model bias.** Generic xG models often mis-price headers and crowded-box shots. Use a set-piece- or header-specific xG model if you can.

### 6.2 Limitations

- CDS describes performance relative to a reference; it is not a causal effect. The ghost counterfactuals are ceteris-paribus.
- 2D tracking without ball height limits how accurately contests can be modelled.
- Component weights are a choice of values (coaching priorities) as much as a statistical estimate. That is why the coach-aligned and predictive weights should both be reported.
- Short corners and corners recycled outside the box have a different structure. Analyse them as a separate stratum.
- GK and outfield contributions interact (a GK who comes for crosses changes how the outfield defends), and they are only approximately separable.

### 6.3 Sample size

**Corners needed per team for a reliable team score.** By Spearman–Brown, to reach reliability $\rho^\star$ with per-corner ICC $\rho$:

$$n = \frac{\rho^\star (1 - \rho)}{(1-\rho^\star)\,\rho}$$

| Per-corner ICC $\rho$ | Typical component | $n$ for $\rho^\star = 0.7$ |
|---|---|---|
| 0.10 | O (organisation, likely) | ≈ 21 |
| 0.05 | C / R | ≈ 44 |
| 0.02 | D (xG conceded) | ≈ 114 |
| 0.005 | Goals conceded | ≈ 465 (more than a season) |

A team defends roughly 150–200 corners a season. **O and C reach reliable team rankings within a season; D needs about a full season; goals never do.** This is the quantitative case for the process components.

**Players.** A defender is the *responsible* contester in perhaps 20–50 corners a season. Individual C and R estimates need 1–2 seasons, or strong shrinkage. Individual O is more stable because every corner gives a sample.

**Models.** A first-contact model is workable with a few thousand corners. A well-calibrated EC model needs **≥ 5,000–10,000 corners**: the xG-smoothed target helps a lot, while a goals-only target needs far more.

**Current project.** The out-of-fold table has 133 corners from 20 A-League matches, about 10 per team. That is enough to **prototype, check face validity and compare specifications**, but not to learn weights, rank teams, or train an EC model from scratch. Recommendations:

- Use the expert weights with a Dirichlet prior (§3.2, approach 4).
- Use the logistic mapping in §4.3(1) instead of a full EC model.
- Refit the first-contact and EC models as more SkillCorner matches become available. No data outside the competition dataset is used in this project.
- Report every team value with its interval.

### 6.4 Team-based, player-based, or both?

**Both, in a hierarchy, with the team as the primary unit.** Defending a corner is a coordinated system, and most of the variance (and most of what coaches can change) sits at team level. Player scores are useful for scouting and individual feedback, but only as **responsibility-weighted shares** of team outcomes. They must be shrunk and shown with uncertainty, and never used to blame a player on the basis of a handful of corners.

### 6.5 Separating individual responsibility from system failure

1. **Variance decomposition of ghost error.**
   $$e_{ij} = \mu + u_{T} + \alpha_{T \times r} + b_{j} + \delta_i + \varepsilon_{ij}$$
   - $u_T$ is the team scheme. $\alpha_{T\times r}$ is a role-within-scheme effect: everyone in that role deviates the same way, which points to coaching or design.
   - $b_j$ is the individual player effect.
   - $\delta_i$ is a corner-wide shock: everyone was out of position at once, for example after a quick corner. That is system or context, not individual.
   - Only $b_j$ and $\varepsilon_{ij}$ count as individual.
2. **Shapley interaction (from §4.3).** Compare the effect of moving *all* defenders to their ghosts with the sum of moving each one alone:
   $$\text{System}_i = \big[\text{EC}(s^{\text{actual}}) - \text{EC}(s^{\text{ghost}})\big] - \sum_j \big[\text{EC}(s^{\text{actual}}) - \text{EC}(s^{\{j\}})\big]$$
   A large positive interaction means a **coordination failure**: gaps between players, two defenders on one attacker, nobody on another. That is a system failure even when each individual error is small.
3. **Assignment clarity.** If marking responsibility is ambiguous (low assignment confidence, overlapping zones, an unassigned dangerous attacker), the failure goes to the system.
4. **Cascades.** When defender $j$'s error forces $k$ to switch, attribute $k$'s resulting deviation to $j$ by time ordering: the first deviation above threshold owns the chain.
5. **Natural experiments.** Players who change teams show whether their individual effect $b_j$ travels with them. An effect that disappears after a transfer was a team or scheme effect.

---

## 7. Implementation roadmap

| Step | Deliverable | Builds on |
|---|---|---|
| 1 | Sequence segmentation ($t_0, t_k, t_c, t_e$) and a corner-level table | `corner_pipeline.classify_corner`, `find_first_contact` |
| 2 | O: threat-weighted ghost error, prior-density exposure, threat-weighted free attackers | `ghost_z`, `exposure_at_contact`, `n_free_near_ball` |
| 3 | First-contact model $\hat p_i$ → C | `contact_loss`, tracking at $t_k$ |
| 4 | D and the GK component from shots, xG and PSxG | `ev_lead_to_shot`, `ev_max_xthreat` |
| 5 | R from clearance and second-ball events, plus a recovery-phase ghost | dynamic events |
| 6 | CDS with expert weights; team mixed model; player shares | `team_report` |
| 7 | Validation suite (§5) and reliability / ICC table | `validity_table`, `auc_with_ci` |
| 8 | EC model v1 (logistic on ghost features) → ghost-substitution $\Delta_{\text{org}}$ → EC timeline | `ghost_trajectories` |
| 9 | At scale: GNN EC model, Shapley attribution, learned weights | Larger dataset |

**Outputs for coaches.**
- Per-corner card with O/C/D/R bars, the process/outcome quadrant, and the EC timeline.
- Per-team season profile with intervals and opponent adjustment.
- Per-player responsibility table with shrunk estimates and the number of corners behind each.

---

### References (method inspiration)
- Singh, K. (2019). *Introducing Expected Threat (xT).*
- Decroos, T., Bransen, L., Van Haaren, J., Davis, J. (2019). *Actions Speak Louder than Goals: Valuing Player Actions in Soccer* (VAEP). KDD.
- StatsBomb. *On-Ball Value (OBV)* methodology notes.
- Le, H. M., et al. (2017). *Data-Driven Ghosting using Deep Imitation Learning.* MIT Sloan SAC.
- Wang, Z., et al. (2024). *TacticAI: an AI assistant for football tactics.* Nature Communications.
- Lundberg, S., Lee, S.-I. (2017). *A Unified Approach to Interpreting Model Predictions* (SHAP).
