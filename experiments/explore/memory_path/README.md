# Exploratory pilot: validation of the memory-path measure at L = 2

Not pre-registered and not part of e03; it imports the code of e03 and of the earlier pilots without changing it. Decided on 2026-12-14 as step (i) of testing the mechanism hypothesis "rollout covariate shift" (Obsidian research note, section "Mechanism hypothesis: rollout covariate shift (2026-12-08)"). That hypothesis is to be tested at L = 1 with the memory-path measure $m_k$ defined below. At L = 1 the measure has no known true value, so it is first checked where the truth is known: a window that determines the state (L = 2, κ = 1), on models that learned the dynamics. At κ = 1, L = 2 observation targets (C) show no edge beyond the trained horizon (sphere pilot 1, mean of 3 seeds: MSE ≤ 0.012 up to k = 10 with K = 4).

**Aim.** A yes/no verdict: does $m_k$ recover the known memory coefficient of the system on C models at L = 2, κ = 1? A "no" stops step (ii) (the measure at L = 1) and opens a separate step of debugging the measure; it is not read as a fact about the mechanism.

**Setup.** Variant C of the horizon pilot (`../horizon/pilot.py`, `TargetModels`): one-step term (observation and latent consistency at k = 1) plus λ · observation targets at k = 2, 3, 4 (trained horizon K = 4), λ = 1, seeds 300–309, 30 000 steps, Adam $10^{-3}$ reduced tenfold for the last 20%, batch 512, generator seed 17, model sizes of e03. Window L = 2, κ = 1 (no observation noise). Models are saved, since step (ii) reuses the training recipe and the measurement code. Systems:
- **henon:** x of the Hénon map (a = 1.4, b = 0.3), data of e03 at κ = 1 as in the earlier pilots; validation on e03's validation trajectories, windows extended to k = 20 (8 600 windows at L = 2; e03's test set is not touched).
- **ar2:** AR(2) with roots of radius 0.9 and angle π/6 (as in e02 and the off-curve pilot), φ = (1.559, −0.81). Data drawn from the stationary distribution (`anchor.envs.lgssm`) with the new generator tag 51 (no draw shared with e02, e03 or the off-curve pilot, which used 50), 2000 trajectories of 64 observations per seed for training and 200 for validation, in units of $\sqrt{\mathrm{Var}(y)}$.

AR(1) is not used (decided 2026-12-15): with a zero memory coefficient the conditional means collapse to one dimension, so the memory direction, and with it the projection below, is undefined; any zero-truth control has this defect.

**Measure.** Notation: encoder φ, dynamics f, decoder r, $u_0 = \varphi(y_{t-1}, y_t)$, $u_k = f^k(u_0)$, $\hat y_{t+k} = r(u_k)$. The memory path at step k is the first-order effect of $y_{t+k}$ on $\hat y_{t+k+2}$ with $\hat y_{t+k+1}$ held fixed:

$$m_k = g_{k+1}^\top P_{k+1} J_f(u_k)\, c_k, \qquad g_{k+1} = \nabla_u (r \circ f)(u_{k+1}), \qquad P_{k+1} = I - \frac{c_{k+1} \nabla r(u_{k+1})^\top}{\nabla r(u_{k+1})^\top c_{k+1}},$$

with $c_k = \partial u_k / \partial y_{t+k}$ at fixed $y_{t+k-1}$ (the code vector). $P_{k+1}$ projects onto the local kernel of the decoder along $c_{k+1}$ (oblique, not orthogonal: the code need not be orthogonal to the gradient of the decoder).
- **Exact $c_k$.** With $s_k = (y_{t+k}, y_{t+k-1})$: $\partial u_k / \partial s_k = (\partial u_k / \partial s_0)\,(\partial s_k / \partial s_0)^{-1}$, and $c_k$ is its first column. $\partial u_k / \partial s_0$ comes from automatic differentiation through the encoder and $f^k$. $\partial s_k / \partial s_0$ is the product of the Hénon Jacobians $\begin{pmatrix} -2a x & b \\ 1 & 0 \end{pmatrix}$ along the true trajectory (unchanged by centring and scaling), and for AR(2) the k-th power of the companion matrix, since a model trained on MSE learns conditional means, which follow the AR(2) recursion. Computed in float64 on a double-precision copy of each model.
- **True values:** henon b = 0.3; ar2 φ₂ = −0.81, at every k.
- **Aggregation:** $m_k$ per validation window, median over windows per seed and k.
- **Descriptive, not in the verdict:** $c_k$ estimated by regression of $u_k$ on $(y_{t+k}, y_{t+k-1})$ in place of the exact one; the norm of the write $\|P_{k+1} J_f(u_k) c_k\|$, the norm of the read $\|P_{k+1}^\top g_{k+1}\|$ and the cosine between them; the condition number of $\partial s_k / \partial s_0$; the rollout MSE per k.

**Predictions** (decided 2026-12-14 and 2026-12-15, before any code was written):
- Steps: group A, k = 0, 1, 2 ($\hat y_{t+k+2}$ is a training target, k + 2 ≤ K); group B, k = 3..6 for henon and 3..8 for ar2 (beyond the trained horizon; B is shorter for henon because the condition number of the Hénon Jacobian product grows about as $e^{2k}$).
- A step counts for a seed only if the model learned the dynamics there: rollout MSE at $k+1$ and $k+2$ at most 0.01 (henon, in units of Var(y)) or at most 0.02 above the optimal MSE from a window of 2 (ar2, `optimal_mse(system, K, history=2)`). Steps that do not count are reported.
- In every counted step: the median over seeds of $m_k$ lies within ±1/6 of the true value (henon ±0.05, ar2 ±0.135), and at least 8 of the 10 seeds lie within ±1/3 (henon ±0.10, ar2 ±0.27).
- Projection stability: in every counted step, at most 10% of the windows (pooled over seeds) have $|\cos(\nabla r(u_{k+1}), c_{k+1})| < 0.1$.
- **Refuted** (the measure is not validated) if any counted step of henon or ar2 misses either tolerance, or the projection is unstable in any counted step.

**Caveats.**
- The validation covers only windows that determine the state. At L = 1 the measure is not identifiable from data and step (ii) needs directions defined by the model itself; this pilot checks the projection and the memory path, not that construction.
- $m_k$ is a first-order quantity at the rollout states, not a measure of information.
- The tolerances were chosen without data, as an admissible relative error.
- That the measure does not invent memory where there is none is checked by a unit test (a linear model with a known answer, where an orthogonal projection gives a wrong value), not by a system with a zero true value.

**Smoke run** (300 steps, both systems, 2026-12-15): `train.py` runs end to end in about 20 s (11 s henon, 8 s ar2) and saves the models and results with the expected shapes (10 seeds × 20 steps, 8 600 validation windows); a saved model reloaded into a fresh `TargetModels` gives identical predictions. Full training is estimated at about 18 min (henon) and 13 min (ar2).

**Training** (2026-12-15, commit 87ed5c6, Mac CPU, both systems in parallel with 2 threads each): about 20 min per system; reloaded models reproduce the stored validation MSE exactly.

## Deviation (2026-12-16): reference of the ar2 MSE condition

Decided after the training MSE was seen and before $m_k$ was measured. Under the condition above, ar2 counted only k = 0: the rollout MSE exceeded the analytic optimum by 0.028–0.048 from k = 3 on, in every seed. On the same 8 600 validation windows, the true predictor $E[y_{t+k} \mid y_t, y_{t-1}] = a_k^\top s_t$ ($a_k$ the first row of the k-th companion power) has an MSE 0.03–0.04 above the analytic optimum (sample variance of y 1.028), and the models are within 0.001–0.006 of it up to k = 10. The condition therefore compared a sample MSE with a population value and its tolerance was smaller than the sampling error. Descriptive check, not in the verdict: the effective rollout coefficients of the models stay within 0.04 of $\varphi_2 = -0.81$ up to step 8.

New condition for ar2: the rollout MSE at $k+1$ and $k+2$ is at most 0.02 above the MSE of the true predictor on the same validation windows. The tolerance, the henon condition, the steps, the tolerances of $m_k$ and the refutation rule are unchanged. The condition of the original design is also reported.

**Run:** not performed; see "Closing (2026-12-17)".

## Closing (2026-12-17): the measure is not identifiable at L = 2

Decided before the full measurement was run; no verdict is given.

**Reduction.** At L = 2 every rollout state $u_k$ is a function of $s_0 = (y_t, y_{t-1})$, so every vector in $m_k$ is tangent to a two-dimensional surface with basis $D_k = \partial u_k / \partial s_0$. With $J_f D_k = D_{k+1}$, $\nabla r(u_j)^\top D_j = G_j = \partial \hat y_{t+j} / \partial s_0$ and $g_{k+1}^\top D_{k+1} = G_{k+2}$, any code vectors $c_k = D_k A_k^{-1} e_1$ give

$$m_k = G_{k+2} A_k^{-1} e_1 - \frac{(G_{k+2} A_{k+1}^{-1} e_1)(G_{k+1} A_k^{-1} e_1)}{G_{k+1} A_{k+1}^{-1} e_1}.$$

The latent geometry, the oblique projection included, cancels. With the exact code vectors ($A_k = \partial s_k / \partial s_0$), $m_k$ equals the true memory coefficient whenever the $G_j$ are the first rows of the true Jacobians. With code vectors defined by the model ($A_k = [G_k; G_{k-1}]$), $m_k = \beta$, the memory coefficient of the rollout in prediction space ($G_{k+2} = \alpha G_{k+1} + \beta G_k$). The pilot therefore tests whether the models learned the sensitivities of their predictions, not the measure.

**Checks** (float64). On an untrained random nonlinear model (16-dimensional latent, 50 windows, k = 0..5): $J_f D_k = D_{k+1}$ exactly, the formula above to $4 \cdot 10^{-13}$, $m_k = \beta$ to $6 \cdot 10^{-11}$. On the trained models (200 validation windows): the formula to $5 \cdot 10^{-14}$ (ar2) and $4 \cdot 10^{-9}$ relative (henon), $m_k = \beta$ to $5 \cdot 10^{-15}$ (ar2) and $6 \cdot 10^{-8}$ (henon).

**Consequence for L = 1.** The rollout states lie on a curve. For any code vector tangent to it, $J_f c_k$ is parallel to $c_{k+1}$, which $P_{k+1}$ removes, so $m_k = 0$ identically (checked on a random model: $|m_k| \le 6 \cdot 10^{-15}$). The measure at L = 1 needs code directions off the curve of the encoder; their definition comes before step (ii).

**Exact $c_k$ on henon.** The check $\nabla r(u_k)^\top c_k \approx 1$ failed from k = 2 on (0.90, 1.09, 1.08, −23.9, 32.8, 46.5 for k = 2..7). The models' sensitivities $G_k$ are within 2–6% of the truth, and the inversion of $\partial s_k / \partial s_0$ (median condition number $1.2 \cdot 10^2$ at k = 2, $7 \cdot 10^4$ at k = 5) amplifies that error. On ar2 the check held (0.89–1.03).

**Disclosure.** A smoke run of `measure.py` on 200 validation windows computed and printed $m_k$ and the verdict lines for both systems before the henon check failure was diagnosed; these numbers were seen. They are not a result (200 windows; for henon, failed $c_k$ check) and are kept in `results/measure_smoke.json`.

**Next.** The validation of $m_k$ moves to a model with memory planted off the encoder curve, once the definition of the code directions exists.
