# Exploratory pilot: reset gain, a test of the rollout covariate shift at L = 1

Not pre-registered and not part of e03; it imports the code of e03 and of the earlier pilots without changing it. Design decided on 2026-12-17, before any code was written (Obsidian research note, section "Mechanism hypothesis: rollout covariate shift (2026-12-08)", subsection "Reset gain").

**Aim.** A test of the mechanism hypothesis "rollout covariate shift" at L = 1: at L = 1 the rollout states represent widening beliefs, and f is trained only on the states of steps 0..K−1. Under observation targets (C) the content of $u_K$ beyond what the decoder reads is unconstrained, so $u_K$ can be novel and the information it carries turns harmful at K + 1; under latent targets (CL) the states stay mixtures of encodings, which f can step from. The memory-path measure $m_k$ is not used: at L = 2 it reduces to prediction gradients, and at L = 1 any code vector tangent to the curve of states gives $m_k = 0$ identically (`../memory_path/README.md`, section "Closing (2026-12-17)"). The reset gain measures instead what the content of $u_k$ beyond the current read does to the next predictions.

**Setup.**
- Variants C and CL of the horizon pilot (`../horizon/pilot.py`, `TargetModels`): one-step term plus λ · observation targets (C) or latent consistency (CL) at k = 2..K, λ = 1, 30 000 steps, Adam $10^{-3}$ reduced tenfold for the last 20%, batch 512, generator seed 17, model sizes of e03. Window L = 1, κ = 1: the only uncertainty is the missing past, as in the hypothesis (κ = 0.8 is left for a later robustness check).
- Trained horizons K = 4 (main) and K = 6 (replication: the change must move with K, not sit at a fixed k); the same K for both systems.
- Seeds 400–409, not used by any earlier experiment (seeds 300–309 shaped the hypothesis). C and CL of one seed share training data and generator, so their differences are paired.
- **henon:** x of the Hénon map (a = 1.4, b = 0.3), data of e03 at κ = 1; validation on e03's validation trajectories, windows extended to k = 20; e03's test set is not touched.
- **ar2:** AR(2) with roots of radius 0.9 and angle π/6, φ = (1.559, −0.81), drawn from the stationary distribution (`anchor.envs.lgssm`) with the new generator tag 52 (50 and 51 are used by the off-curve and memory-path pilots); 2000 trajectories of 64 observations per seed for training and 200 for validation, in units of $\sqrt{\mathrm{Var}(y)}$.
- 8 training jobs (2 systems × 2 variants × 2 K) of 10 seeds each; all on one device (Mac CPU); models are saved.

**Measure.** Notation: encoder φ, dynamics f, decoder r, $u_0 = \varphi(y_t)$, $u_k = f^k(u_0)$, $\hat y_{t+k} = r(u_k)$. The measure targets the memory of the rollout itself (what $u_k$ carries beyond what the decoder reads), not the memory of the true system.
- **Reference state:** $\varphi(y^*)$ with $r(\varphi(y^*)) = r(u_k)$, the point of the encoder curve read as $u_k$. With several solutions, the one nearest to $u_k$ (smallest remainder, so memory is not inflated); the share of windows with several solutions is reported. The reference $\varphi(r(u_k))$ is not used, because it reports false memory whenever $r \circ \varphi \ne \mathrm{id}$.
- **Reset counterfactual:** $\Delta_{k,j} = r(f^j(u_k)) - r(f^j(\varphi(y^*)))$, j ≥ 1.
- **Reset gain:** $Z_{k,j} = \mathrm{MSE}_\text{reset}(k, j) - \mathrm{MSE}_\text{rollout}(k, j)$ against $y_{t+k+j}$. $Z > 0$: the content off the curve carries information; $Z < 0$: it harms. $Z = -2\,E[\Delta\, e_\text{reset}] - E[\Delta^2]$ with $e_\text{reset} = \hat y_\text{reset} - y$ (alignment and size, both reported). The predictions use j = 1.
- **Novelty:** $\nu_k$ = distance of $u_k$ to its nearest neighbour in $\mathcal S = \{u_j(\text{training window}) : j < K\}$, the states f was trained to step from, divided by the median nearest-neighbour distance within $\mathcal S$; computed on validation windows, so $\nu_k \approx 1$ for $k < K$ by construction. Scale-free, so comparable between C and CL.
- **Descriptive, not in the verdict:** the remainder $\delta_k = u_k - \varphi(y^*)$ (the size of the content beyond the current read; nonzero and wanted for $k < K$, where it encodes the belief); the encoder–decoder mismatch $\varphi(r(u_k)) - \varphi(y^*)$; for ar2 the reset gain of the optimal predictor (conditional means against the reset), computed analytically, as a reference for the natural level and decay of $Z$.

**Gate** (before any training; hand-built AR(2) models at L = 1, no training, on the ar2 validation windows):
- **Base (helpful memory):** $u$ = conditional mean of $s = (y_t, y_{t-1})$ given $y_t$; $\varphi(y) = (y, \rho_1 y)$ (a line), $f(u) = A u$ (companion matrix), $r(u) = u_1$. The rollout states are the exact beliefs, off the line for k ≥ 1; the reset predicts $\rho_1 \hat y_{t+k}$, so $Z_k = E[(\rho_1 \hat y_{t+k} - \hat y^\text{opt}_{t+k+1})^2] \ge 0$.
- **Null (no memory):** $f'(u) = \varphi(\rho_1 r(u))$; the states stay on the line, $\delta_k = 0$ and $Z_k = 0$ exactly.
- **Harmful (planted novelty):** a third latent coordinate $w$, not read by r, zero on the encoder curve, produced from step K on as a fixed function of $y_t$ and added to the next prediction; $w$ is uncorrelated with the optimal prediction error, so $Z_k = Z_k^\text{base} - E[w^2]$ for $k \ge K$.
- **Invariance:** each model also under a nonlinear invertible map h of the latent; Z depends only on predictions and must not change; $\nu_k$ may change (descriptive).
- **Criteria:** (1) Z from the measurement code equals Z from the formulas on the same windows to $10^{-8}$, for all models with and without h; (2) base Z > 0, null $|Z| \le 10^{-8}$, harmful Z < 0 for $k \ge K$; (3) in the harmful model $\nu_k$ for $k \ge K$ exceeds that of the base model on the same windows (paired); the rise of $\nu_k$ in the base model is reported as novelty without harm; (4) $Z_0 = 0$ in all models. Failing any criterion stops the pilot before training.
- In the base model $\nu_k$ rises at k = K although f is exact (its states lie on a new line), so $\nu_k$ measures whether f has seen a state, not whether the state harms; this is why the predictions include the window-level link between Z and $\nu_k$.

**Predictions** (decided 2026-12-17, before any code was written):
- Qualitative: C: $Z_{k,1} > 0$ for $k < K$, falling from $k = K$. CL: $Z_{k,1} > 0$. Key, free of the natural decay of Z with k (shared by C and CL on the same data): $Z_\text{CL} - Z_\text{C} \approx 0$ for $k < K$, growing from $k = K$. $\nu_k$ under C rises from $k = K$ more than under CL; within C, the fall of Z goes with the rise of $\nu_k$.
- Aggregation: per seed and k, $Z_k$ from the MSE over all validation windows (windows are not the unit of replication; they overlap within trajectories). Paired differences $D_k = Z_{\text{CL},k} - Z_{\text{C},k}$ per seed; median over seeds and the number of seeds with the predicted sign.
- Thresholds, per system and K:
  - **Main:** the contrast of $D_k$ (mean over $k = K..K+2$ minus mean over $k = 1..K-1$) is positive in at least 8 of 10 seeds, and its median over seeds is at least 0.25 × the median over seeds of the mean of $Z_\text{C}$ over $k = 1..K-1$ (after K the advantage of CL grows by at least a quarter of what the C rollout gained from its memory inside the horizon; 0.25 is a stated choice). Under no effect, 8/10 or more positive seeds has probability ≈ 5.5%.
  - **Auxiliary, required for the main threshold:** the mean of $Z_\text{C}$ over $k = 1..K-1$ is positive in at least 8 of 10 seeds; otherwise the main threshold is undefined and this part of the hypothesis fails.
  - **Novelty:** the contrast of the medians of $\nu_k$ over windows (same steps), paired C − CL, is positive in at least 8 of 10 seeds with median at least 0.25.
  - **Link:** under C at $k = K$, the Spearman correlation over windows between the window's contribution to Z (difference of squared errors) and $\nu_K$ is negative in at least 8 of 10 seeds with median at most −0.1.
- **Verdict:** K = 4 on both systems is the main test; failing on either system means the hypothesis does not pass. K = 6 is a replication with the same criteria; its failure with K = 4 passing means the change does not move with K, reported separately.
- **Correctness check before any result:** $|Z_{0,j}| \le 10^{-8}$; otherwise nothing is reported. The smoke run of the measurement checks shapes and controls only and prints no Z.
- **Descriptive:** the optimal-predictor reference for ar2, the first k where $D_k$ crosses a threshold, per-k values, means with bootstrap intervals over seeds.

**Caveats.**
- The gate is linear at its core (nonlinearity only through h); it does not test the behaviour of the reset gain on chaotic Hénon.
- $\nu_k$ measures whether f has seen a state, not whether the state harms (see the gate).
- Validation uses e03's validation trajectories, on which the earlier pilots that shaped the hypothesis were measured; the models here are new (new seeds and, for henon, new training trajectories; for ar2 new data).
- The thresholds were chosen without data on the scale of Z; the relative main threshold takes its scale from $Z_\text{C}$ inside the horizon, a different quantity from the one tested.

**Supplement (2026-12-17, before any code of the measure): no solution for $y^*$.** If $r(u_k)$ lies outside the values of $r \circ \varphi$ on the grid, $y^*$ is the grid point with the nearest read, $\arg\min_y |r(\varphi(y)) - r(u_k)|$; the reset then also shifts the current read. The share of such windows and the size of the read shift are reported; these windows stay in the verdict, since excluding them would drop the most novel states, where the hypothesis lies. The grid for $y^*$ spans ±6 standard deviations of y.

## Measurement smoke (2026-12-17, before any result)

- The smoke run of `measure.py` (300 windows, 2 seeds per job) failed the correctness check: max $|Z_0| = 0.076$ against the tolerance $10^{-8}$; nothing was written and no Z for $k \ge 1$ was shown. Cause: with 2001 grid points (cell ≈ 0.006 in units of y), two solutions of $r(\varphi(y)) = r(u_0)$ inside one cell give no sign change and are both missed, including $y_t$ itself; this happened in 32 of 4800 smoke windows, always where $r \circ \varphi$ has a local extremum within ±0.02 of $y_t$. The same miss would bias the reference for $k \ge 1$.
- **Deviation:** the grid for $y^*$ has 20 001 points over the same span (±6 standard deviations of y). On the smoke windows no solution was missed and max $|Z_0| \le 8 \cdot 10^{-15}$ (also with 200 001 points). A finer grid lowers but does not exclude missed close pairs for $k \ge 1$, where the true solution is unknown. `reset_gain` is called on chunks of 1000 windows (memory); Z is the mean of the per-window contributions, the alignment and size terms are window-weighted means of the chunks.
- **Shape of $r \circ \varphi$** (seeds 400–409, 0.5–99.5% range of the training y; no Z computed): close to the identity, as the shared one-step term ties $u_1$ to $\varphi(y_{t+1})$ and $r(u_1)$ to $y_{t+1}$; median correlation with y 0.98–1.00 except Hénon CL K = 6 (0.88, range of $r \circ \varphi$ compressed, e.g. [−1.51, 0.70] for seed 400 against data in [−2.13, 1.41]); local extrema per seed: AR(2) C 0–1, AR(2) CL 0–10, Hénon C 3–13, Hénon CL 1–17. Several solutions are therefore mostly close to each other (small ripples around the identity), not far folds of the curve.
- **Added, descriptive only (the verdict is unchanged):** (1) per k the mean of $|y^* - r(u_k)|$, the distance of the reference observation from the current prediction; (2) Z over the windows with exactly one solution, with their share.

## Measurement run 1 (2026-12-18, failed the correctness check)

- The full run of `measure.py` (commit 27ee24c; 8 jobs × 10 seeds × 8800 windows) stopped at the check $|Z_0| \le 10^{-8}$: max $|Z_0| = 5.4 \cdot 10^{-3}$; nothing was written and no Z for $k \ge 1$ was shown. Checks (a) and (c) passed.
- Cause: 309 of 704 000 windows (none in AR(2) C) have $y_t$ next to a local extremum of $r \circ \varphi$, where $r(\varphi(y)) = r(u_0)$ has two solutions $5 \cdot 10^{-7}$ to $6 \cdot 10^{-4}$ apart, inside one cell of the 20 001-point grid ($6 \cdot 10^{-4}$); both are missed and a far solution is taken. No finite grid removes this, since the gap can be arbitrarily small.
- **Deviation:** `reset_gain` also searches the cells around each interior grid point where $|r(\varphi(y)) - r(u_k)|$ has a local minimum without a sign change: the extremum of $r \circ \varphi$ there is found by golden section, and if the sign changes at it, each side is bisected for one solution. The rest of the rule (nearest solution, flags, $y^*$) is unchanged. New test: two solutions $2 \cdot 10^{-6}$ apart inside one cell. On all 704 000 windows at k = 0: max $|Z_0| \le 5.4 \cdot 10^{-14}$; one window keeps a remainder of $2.5 \cdot 10^{-8}$ (a nearly tangential pair, $|y^* - y_t| = 6 \cdot 10^{-10}$). Several extrema inside one cell could still hide solutions; at $k \ge 1$ this cannot be checked.

## Clarification (2026-12-17, before any result)

Two points of the design left open, settled while writing `measure.py` and before any Z for $k \ge 1$ was seen:
- **Verdict in two levels**, per system and K, the same for the replication: (i) **harm**: C-specific harm beyond K, the main threshold together with the auxiliary one; (ii) **explained by novelty**: (i) and the novelty and link thresholds. The main test passes a level if it passes at K = 4 on both systems.
- **First k with $D_k$ above a threshold** (descriptive): the first $k \ge 1$ at which the median of $D_k$ over seeds reaches $0.25 \times$ the median over seeds of the mean of $Z_\text{C}$ over $k = 1..K-1$, the scale of the main threshold.

## Training (2026-12-17)

`train.py` (commit 2d26b0f), 8 jobs, 30 000 steps, Mac CPU (4 threads), 10–15 min per job; Hénon jobs in one run, AR(2) jobs in a resumed run after an interruption (same machine and commit; finished jobs skipped). All jobs passed the save-and-reload check. Validation MSE over k ≤ K, mean over seeds (worst seed): Hénon C 0.275 (0.277) at K = 4, 0.362 (0.365) at K = 6; Hénon CL 0.303 (0.328), 0.497 (0.927, seed 403); AR(2) C 0.745 (0.752), 0.754 (0.762); AR(2) CL 0.830 (0.918), 0.885 (1.095, seed 405). The large CL training losses on AR(2) (up to ~1 250) come from the latent scale: the one-step latent error is close to $(1 - \rho_1^2)$ times the mean squared latent, the unpredictable part of $y_{t+1}$ at L = 1; the observation read at k = 1 matches C. All seeds enter the measurement (no exclusion rule).

## Gate design (2026-12-17, before the first gate run)

- All three models share the latent $(m_1, m_2, w, c)$: the conditional mean $m$, the coordinate $w$ not read by r, and a clock $c$ (0 on the encoder curve, +1 per step), which a stationary f needs to act from step K on. Base: $w = 0$ throughout. Null: $f'(u) = \varphi(\rho_1 r(u))$, which also resets the clock.
- The formula $Z_K = Z_K^\text{base} - E[w^2]$ of the harmful model is exact (in the population) at $k = K$ only; for $k > K$ the written $w$ already sits in the belief. The oracle of criterion 1 is therefore the explicit computation from each model on the same windows, not a closed form.
- S for $\nu_k$: 20 000 training states, equally from each $j < K$, drawn with a fixed generator from the training draw of seed 400; the same rule is used in the measurement.

## Gate runs (2026-12-17)

`gate.py`; K = 4 and 6; 11 400 (K = 4) and 11 000 (K = 6) validation windows; results in `results/gate.json` (run 1), `results/gate_run2.json` (run 2), `results/gate_run3.json` (run 3). In all three runs the measurement code passed criteria 1 and 4 (code against oracle within $8 \cdot 10^{-16}$ where the oracle applied the same reference rule; $Z_0 = 0$), the null model gave $Z = 0$ at every k, the base model $Z > 0$ (0.044, 0.107, 0.117, 0.073, 0.021 for k = 1..5 at K = 4; 0.046, 0.110, 0.119, 0.073, 0.021 on the windows of K = 6), and $Z$ was invariant under h within $3 \cdot 10^{-16}$. The failures were in the construction of the harmful model and of the novelty check:

- **Run 1 (failed).** $w = m_1$ written at every step from K on fed back into the belief and grew (Z down to −4.7 at K = 6), pushing reads outside the grid, where the code applied the no-solution rule and the oracle did not (difference $3 \cdot 10^{-4}$); for $k > K$ the reset inherits the contaminated read, so the sign of Z is not determined (Z = +0.068 at K = 4, k = 5). The clock dominated $\nu_k$ (values in the thousands in both models), and the paired difference at K = 4, k = 5 was negative.
- **Deviation after run 1:** $w$ is written once, at $c = K - 1$; criteria 2 (harmful) and 3 are taken at $k = K$ only, where the formula is exact; $\nu_k$ in the gate is computed without the clock coordinate (a device of the hand-built models, absent in trained ones); the oracle applies the no-solution rule (nearest end of the grid).
- **Run 2 (failed).** At K = 4 the harmful model gave $Z_K = +0.054$ (formula 0.055): $w = m_1$ at step K − 1 has $E[w^2] \approx 0.018$, below the helpful memory $Z^\text{base}_K = 0.073$. The margin $E[w^2] \approx 1.6$ stated when the design was proposed was wrong (a sensitivity coefficient was taken for the variance of $m_1$). K = 6 passed.
- **Deviation after run 2:** $w = m_1 / \mathrm{sd}(m_1 \text{ at step } K-1)$, the standard deviation known analytically, so $E[w^2] = \mathrm{Var}(y)$: planted novelty of the size of the signal.
- **Run 3 (passed, both K).** Criterion 1: $\le 8 \cdot 10^{-16}$. Criterion 2: base Z > 0 for $k \ge 1$, null $|Z| \le 10^{-8}$, harmful $Z_K$ = −0.946 (K = 4; formula −0.937) and −0.999 (K = 6; formula −1.011). Criterion 3: median paired difference of $\nu_K$, harmful − base, 2 075 (K = 4) and 2 479 (K = 6). Criterion 4: $Z_0 = 0$. No-solution windows: none, except 0.2% at K = 6, k = 8 in the harmful model.
- Descriptive: in the base model $\nu_k$ jumps at $k = K$ for K = 4 (median 655), as expected for exact dynamics on a new line of states, but not for K = 6 (median 1.5), where the states at k = 6 lie close to lines already in S; the toy S is far denser than in trained models, so these values say nothing about the scale of $\nu_k$ in the run.
- The metadata of run 3 record `git_dirty: true`, since `gate.py` was not yet committed; the committed `gate.py` is the code of run 3.

## Measurement run 2 (2026-12-18): results

`measure.py` at commit 4e11f06 (clean), Mac CPU under `caffeinate -i`, 2510 s; 8 jobs × 10 seeds × 8800 validation windows; `results/measure.json`. Correctness checks: (a) per-seed maps equal to the ensemble (difference 0); (b) max $|Z_0| = 5.4 \cdot 10^{-14}$; (c) gate base model reproduced exactly.

**Verdict:** no level passes. Main test (K = 4, both systems): harm no, explained by novelty no. Replication (K = 6): harm no, explained by novelty no.

| system, K | main: contrast > 0 / median / bar | auxiliary | novelty: > 0 / median | link: < 0 / median |
|---|---|---|---|---|
| Hénon, 4 | 7/10 / 0.077 / 0.062 (fail) | 10/10 (pass) | 10/10 / 247 (pass) | 8/10 / −0.066 (fail) |
| AR(2), 4 | 0/10 / −0.179 / 0.016 (fail) | 10/10 (pass) | 10/10 / 630 (pass) | 0/10 / +0.170 (fail) |
| Hénon, 6 | 6/10 / 0.073 / 0.149 (fail) | 10/10 (pass) | 10/10 / 336 (pass) | 7/10 / −0.083 (fail) |
| AR(2), 6 | 1/10 / −0.096 / 0.020 (fail) | 10/10 (pass) | 9/10 / 288 (pass) | 8/10 / −0.033 (fail) |

Mean $Z_{k,1}$ over seeds, k = 0..K+2 (95% bootstrap intervals over seeds in `measure.json`):
- Hénon K = 4: C 0, 0.128, 0.210, 0.482, 0.288, 0.332, 0.493; CL 0, 0.199, 0.212, 0.420, 0.492, 0.374, 0.445; D 0, 0.071, 0.002, −0.062, 0.204, 0.042, −0.048.
- AR(2) K = 4: C 0, 0.015, 0.069, 0.112, 0.101, 0.018, −0.116; CL 0, −0.012, 0.133, 0.467, −0.276, 0.096, 0.058; optimal predictor 0, 0.046, 0.112, 0.123, 0.077, 0.022, 0.000.
- Hénon K = 6: C 0, 0.260, 0.470, 0.736, 1.075, 1.054, 0.634, 0.514, 0.388; CL 0, 0.204, 0.262, 0.335, 0.385, 0.319, 0.400, 0.378, 0.439.
- AR(2) K = 6: C 0, 0.032, 0.091, 0.121, 0.114, 0.056, −0.016, −0.081, −0.127; CL 0, 0.223, 0.701, 0.848, 0.441, 0.056, 0.207, 0.336, 0.349; optimal predictor as for K = 4, then 0.013, 0.034.

Descriptive:
- Median $\nu_k$ about 0.5–2 for $k < K$ in both variants; from $k = K$ in the hundreds, C 285–1275, CL 58–323.
- First k with median $D_k$ at or above the bar: Hénon K = 4: 4; AR(2) K = 4: 2; Hénon K = 6: none; AR(2) K = 6: 1.
- Windows with several solutions (mean over seeds, range over k): AR(2) C 0–6%, AR(2) CL 7–47%, Hénon C 27–73%, Hénon CL 63–93%; without a solution at most 8%. The median Z over single-solution windows is undefined for Hénon K = 6 (some seeds have no such window at some k).
- The phenomenon in these models (validation MSE of `train.py`, k = 1..10): C has lower MSE than CL for k = 2..K in 10/10 seeds on both systems; beyond K, C has higher MSE than CL on Hénon from k = K + 1 (K = 4: in 10, 10, 9, 9, 8, 8 of 10 seeds for k = 5..10; K = 6: 10/10 for k = 7..10), on AR(2) from k = 8–9 (K = 4: 7, 10, 10 of 10 for k = 8..10; K = 6: 8, 9, 10 of 10). The median MSE of C beyond K exceeds Var(y) (Hénon up to 1.36 at K = 4 and 1.61 at K = 6; AR(2) up to 1.86), that of CL stays near it (up to 1.24 and 1.18).

## Reading (2026-12-18)

The predictions of the rollout covariate shift are not supported at K = 4 or K = 6: under C the reset gain does not fall from K relative to CL, and novelty, which does rise more under C from K, is not linked to the window contributions to Z. Within what the reset gain can see, harm from the content of the state beyond the current read is therefore not the cause of the information loss of C beyond K at L = 1; the measure passed the gate, where it detected such harm. The result does not exclude a harm shared by the rollout and the reset, such as an overconfident read: the reset replaces the state by an encoding read as the same prediction, so it keeps such a harm, and Z is positive even for the optimal AR(2) predictor. Descriptive and not tested: beyond K the MSE of C exceeds Var(y) (up to 1.36–1.86), that of CL stays near it, consistent with predictions that keep their amplitude after losing information.

**Conclusion.** The mechanism in the form "novel states harm" is set aside. Next candidate: an overconfident read beyond the trained horizon (predictions that keep their variance while their covariance with y falls), to be tested as a new step with its own predictions.
