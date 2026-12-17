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

**Gate run:** to be added.

**Run:** to be added.
