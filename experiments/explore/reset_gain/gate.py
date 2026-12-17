"""
Gate of the reset-gain pilot (README.md in this directory, sections "Gate"
and "Gate design (2026-12-17)"): hand-built AR(2) models at L = 1, no
training, on the ar2 validation windows (generator tag 52).

All three models share the latent (m1, m2, w, c): the conditional mean
m = E[(y_t, y_{t-1}) | y_t] propagated by the companion matrix, a coordinate
w the decoder does not read, and a clock c (0 on the encoder curve, +1 per
step).
- base: w = 0 throughout (helpful memory: the exact beliefs);
- null: f(u) = phi(rho_1 r(u)) (every step returns to the encoder curve);
- harmful: at c = K - 1 only, f writes w = m1 / sd(m1 at step K - 1), so
  E[w^2] = Var(y), and the next step adds w to the belief once (planted
  novelty in u_K, harm at K + 1). Run 1 failed with a w written at every step
  from K on, run 2 with w = m1, whose size was below the helpful memory at K = 4.
Each model is also run under h(u) = u + 0.5 tanh(u) (coordinatewise).

Usage: uv run python -u experiments/explore/reset_gain/gate.py
"""

import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "e03_henon_latent"))

from design import LEN_TRAJ, N_TRAJ, N_VAL_TRAJ

from anchor.diagnostics import novelty, reset_gain
from anchor.envs.lgssm import ar2, observation_autocovariance, sample_observations
from anchor.tracking import environment, git_state

OUT = (
    HERE / "results" / "gate_run3.json"
)  # runs 1 and 2 (failed): gate.json, gate_run2.json
TAG = 52  # generator tag of the ar2 data of this pilot
TRAIN_SEED = 400  # the training draw of the first seed provides S
KS = (4, 6)
N_S = 20_000  # states in S, equally from each j < K (decided 2026-12-17)
GRID = torch.linspace(-6.0, 6.0, 2001, dtype=torch.float64)
TOL = 1e-8
SYSTEM = ar2(0.9, np.pi / 6, 1.0)
PHI1, PHI2 = SYSTEM.phi
RHO1 = PHI1 / (1 - PHI2)
A = torch.tensor([[PHI1, PHI2], [1.0, 0.0]], dtype=torch.float64)


def draw(n, *key):
    """Observation trajectories (n, LEN_TRAJ) in units of sqrt(Var(y))."""
    scale = np.sqrt(observation_autocovariance(SYSTEM, 1)[0])
    rng = np.random.default_rng([TAG, *key])
    return torch.from_numpy(sample_observations(SYSTEM, n, LEN_TRAJ, rng) / scale)


def spans(series, span):
    """All windows of `span` consecutive values, (n, span)."""
    idx = torch.arange(series.shape[1] - span + 1)[:, None] + torch.arange(span)
    return series[:, idx].reshape(-1, span)


def phi(y):
    z = torch.zeros_like(y)
    return torch.stack([y, RHO1 * y, z, z], -1)


def r(u):
    return u[..., 0]


def models(K):
    """Dynamics of the three models for a trained horizon K."""

    def base(u):
        m = u[..., :2] @ A.T
        return torch.cat([m, torch.zeros_like(m[..., :1]), u[..., 3:] + 1], -1)

    def null(u):
        return phi(RHO1 * r(u))

    # m1 at step K - 1 is c y_t with c the first entry of A^(K-1) (1, rho_1); Var(y_t) = 1
    sd = (
        torch.linalg.matrix_power(A, K - 1)
        @ torch.tensor([1.0, RHO1], dtype=torch.float64)
    )[0].abs()

    def harmful(u):
        m = u[..., :2] @ A.T
        m = torch.cat([m[..., :1] + u[..., 2:3], m[..., 1:]], -1)
        w = torch.where(
            u[..., 3:] == K - 1, u[..., :1] / sd, torch.zeros_like(u[..., :1])
        )
        return torch.cat([m, w, u[..., 3:] + 1], -1)

    return {"base": base, "null": null, "harmful": harmful}


def h(u):
    return u + 0.5 * torch.tanh(u)


def h_inv(z):
    x = z / 1.5
    for _ in range(60):
        x = x - (h(x) - z) / (1 + 0.5 * (1 - torch.tanh(x) ** 2))
    return x


def transformed(f):
    """(phi, f, r) of a model under the latent map h."""
    return (lambda y: h(phi(y))), (lambda u: h(f(h_inv(u)))), (lambda u: r(h_inv(u)))


def rollout(f, u, k):
    for _ in range(k):
        u = f(u)
    return u


def oracle(f, u, y):
    """
    Z from explicit predictions: in the model's own coordinates r o phi = id,
    so y* = r(u_k), or the nearest end of the grid when r(u_k) lies outside it.
    """
    roll = r(f(u))
    reset = r(f(phi(r(u).clamp(GRID[0], GRID[-1]))))
    return ((reset - y) ** 2).mean() - ((roll - y) ** 2).mean()


def reference_set(f, train, K, gen):
    """N_S training states u_j, j < K, equally from each j."""
    per = N_S // K
    out = []
    for j in range(K):
        u = rollout(f, phi(train[:, 0]), j)
        out.append(u[torch.randperm(len(u), generator=gen)[:per]])
    return torch.cat(out)


def gate(K, train, val):
    steps = list(range(K + 3))  # k = 0..K+2, j = 1
    res = {}
    for name, f in models(K).items():
        gen = torch.Generator().manual_seed(0)
        S = reference_set(f, train, K, gen)
        for tag, (p, fm, rm) in (("plain", (phi, f, r)), ("h", transformed(f))):
            rows = []
            for k in steps:
                u = rollout(f, phi(val[:, 0]), k)  # original coordinates
                uk = u if tag == "plain" else h(u)
                out = reset_gain(fm, rm, p, uk, val[:, k + 1], 1, GRID)
                row = {
                    "k": k,
                    "z": out["z"].item(),
                    "z_oracle": oracle(f, u, val[:, k + 1]).item(),
                    "alignment": out["alignment"].item(),
                    "size": out["size"].item(),
                    "several_roots": out["several_roots"].double().mean().item(),
                    "no_root": out["no_root"].double().mean().item(),
                }
                Sk = S if tag == "plain" else h(S)
                # the clock is a device of the hand-built models: nu without it
                row["nu"] = novelty(uk[:, :3], Sk[:, :3])
                if name == "harmful" and k == K:
                    row["mean_w2"] = (u[:, 2] ** 2).mean().item()
                rows.append(row)
            res[(name, tag)] = rows
    return res


def criteria(K, res):
    out, ok = {}, True
    c1 = max(abs(row["z"] - row["z_oracle"]) for rows in res.values() for row in rows)
    out["1_code_vs_oracle_max"] = c1
    ok &= c1 <= TOL
    for tag in ("plain", "h"):
        b = res[("base", tag)]
        n = res[("null", tag)]
        hm = res[("harmful", tag)]
        c2 = (
            all(row["z"] > 0 for row in b[1:])
            and all(abs(row["z"]) <= TOL for row in n)
            and hm[K]["z"] < 0
        )
        out[f"2_signs_{tag}"] = c2
        ok &= c2
        c4 = all(abs(rows[0]["z"]) <= TOL for rows in (b, n, hm))
        out[f"4_z0_{tag}"] = c4
        ok &= c4
        inv = max(
            abs(x["z"] - y["z"])
            for m in ("base", "null", "harmful")
            for x, y in zip(res[(m, "plain")], res[(m, tag)], strict=True)
        )
        out[f"invariance_max_{tag}"] = inv
    b, hm = res[("base", "plain")], res[("harmful", "plain")]
    diff = (hm[K]["nu"] - b[K]["nu"]).median().item()
    out["3_nu_harmful_minus_base_median_at_K"] = diff
    c3 = diff > 0
    out["3_nu"] = c3
    ok &= c3
    out["pass"] = bool(ok)
    return out


def main():
    torch.set_num_threads(4)
    start, t0 = datetime.now(UTC).isoformat(), time.time()
    x = torch.linspace(-3, 3, 101, dtype=torch.float64)
    assert (h_inv(h(x)) - x).abs().max() < 1e-12, "h_inv is not the inverse of h"
    result = {}
    for K in KS:
        train = spans(draw(N_TRAJ["large"], 0, TRAIN_SEED), 1)
        val = spans(draw(N_VAL_TRAJ, 1), K + 4)
        res = gate(K, train, val)
        crit = criteria(K, res)
        print(f"\nK = {K}: {val.shape[0]} validation windows, |S| = {N_S // K * K}")
        for (name, tag), rows in res.items():
            print(
                f"  {name:7s} {tag:5s} Z ",
                [round(row["z"], 4) for row in rows],
                " no root",
                [round(row["no_root"], 3) for row in rows],
                " median nu",
                [round(row["nu"].median().item(), 2) for row in rows],
            )
        hm = res[("harmful", "plain")][K]
        zb = res[("base", "plain")][K]["z"]
        print(
            f"  harmful at k = K: Z {hm['z']:.4f}, Z_base - E[w^2] {zb - hm['mean_w2']:.4f}"
        )
        print("  criteria:", crit)
        for rows in res.values():
            for row in rows:
                row["nu_median"] = row.pop("nu").median().item()
        result[f"K{K}"] = {
            "criteria": crit,
            "models": {f"{n}_{t}": rows for (n, t), rows in res.items()},
        }
    result["pass"] = all(result[f"K{K}"]["criteria"]["pass"] for K in KS)
    result["meta"] = {
        **git_state(),
        **environment("cpu"),
        "start": start,
        "duration_s": time.time() - t0,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2))
    print(
        f"\ngate: {'pass' if result['pass'] else 'FAIL'}  ({time.time() - t0:.0f} s, {OUT})"
    )


if __name__ == "__main__":
    main()
