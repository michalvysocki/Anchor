"""
Measurement and verdict of the memory-path validation pilot (README.md in
this directory, sections "Measure", "Predictions" and "Deviation
(2026-12-16)"): m_k with the exact code vectors c_k on the saved C models,
per validation window, in float64; the verdict follows the README.

Before any m_k is computed, the script checks on 64 windows of each system
that the dynamics used here reproduce the model's rollout and that
memory_path agrees with the same formula computed by reverse-mode autograd.

Usage: uv run python -u experiments/explore/memory_path/measure.py [n_windows] [threads]
n_windows (default: all) limits the windows used for m_k (smoke runs);
MEASURE_OUT (default ./results/measure.json) is the output file.
"""

import importlib.util
import json
import os
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("train", HERE / "train.py")
train = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(train)

# e03 module, on sys.path through the horizon pilot
from design import X_MEAN, X_VAR

from anchor.diagnostics import memory_path
from anchor.envs.henon import state_jacobian
from anchor.envs.lgssm import companion_power
from anchor.tracking import environment, git_state

RESULTS = HERE / "results"
OUT = Path(os.environ.get("MEASURE_OUT", str(RESULTS / "measure.json")))
# system: (true value, tolerance of the median, last step of group B)
SPEC = {"henon": (0.3, 0.05, 6), "ar2": (-0.81, 0.135, 8)}
GROUP_A = (0, 1, 2)
MSE_HENON = 0.01  # at most, in units of Var(y)
MSE_AR2 = 0.02  # at most above the true predictor on the same windows
MIN_SEEDS = 8  # of the 10 seeds within twice the tolerance
COS_MIN, COS_FRAC = 0.1, 0.1  # at most 10% of windows with |cos| < 0.1
N_CHECK = 64


def load(name):
    m = train.horizon.TargetModels(train.VARIANT, train.PAST, train.SEEDS)
    m.load_state_dict(torch.load(RESULTS / "models" / f"{name}_C.pt"))
    return m.double().requires_grad_(False)


def flat(fn, n_models):
    """An ensemble map on (M, B, D) as a map on (M * B, D), the interface of memory_path."""

    def g(x):
        y = fn(x.view(n_models, -1, x.shape[-1]))
        return y.reshape(x.shape[0], *y.shape[2:])

    return g


def rollout_states(m, w, steps):
    """u_0 = phi(window), u_1..u_steps: (steps + 1, M, B, D)."""
    z = m.encode(w, 0)
    return torch.stack([z, *m.rollout(z, steps)])


def true_jacobians(name, system, v, steps):
    """d s_k / d s_0 with s_k = (y_{t+k}, y_{t+k-1}), k = 0..steps: (steps + 1, B, 2, 2)."""
    if system is None:
        x = (
            v * np.sqrt(X_VAR) + X_MEAN
        )  # raw Hénon x (kappa = 1: y is x centred and scaled)
        return torch.stack([state_jacobian(x[:, 1 : 1 + k]) for k in range(steps + 1)])
    return torch.stack(
        [
            torch.from_numpy(companion_power(system, k)).expand(v.shape[0], 2, 2)
            for k in range(steps + 1)
        ]
    )


def code_vectors(m, v, S):
    """
    Rollout states U (steps + 1, M, B, D) and the code vectors: the columns of
    d u_k / d s_k = (d u_k / d s_0)(d s_k / d s_0)^{-1}, c (first) and c2 (second).
    """
    steps = S.shape[0] - 1
    w = v[None, :, : train.PAST].expand(len(train.SEEDS), -1, -1).contiguous()
    cols = []
    for i in (1, 0):  # window position of y_t, then of y_{t-1}
        e = torch.zeros_like(w)
        e[..., i] = 1.0
        U, dU = torch.func.jvp(lambda x: rollout_states(m, x, steps), (w,), (e,))
        cols.append(dU)
    D = torch.stack(cols, -1)  # (steps + 1, M, B, D, 2)
    C = D @ torch.linalg.inv(S)[:, None]
    return U, C[..., 0], C[..., 1]


def grad_r(m, U):
    """grad r(u) per state, same shape as U (steps + 1, M, B, D)."""
    out = []
    for u in U:  # the ensemble layers take (M, B, D)
        x = u.detach().requires_grad_()
        out.append(torch.autograd.grad(m.decode(x).sum(), x)[0])
    return torch.stack(out)


def check(m, v, S):
    """Rollout recursion and memory_path against reverse-mode autograd, on N_CHECK windows."""
    M = len(train.SEEDS)
    U, c, _ = code_vectors(m, v[:N_CHECK], S[:, :N_CHECK])

    def f(u):
        return m.step(u, False)

    err_f = max((f(U[k]) - U[k + 1]).abs().max().item() for k in range(S.shape[0] - 1))
    assert err_f < 1e-12, f"dynamics do not reproduce the rollout: {err_f:.2e}"
    err_m = 0.0
    for k in range(S.shape[0] - 2):
        fast = memory_path(
            flat(f, M),
            flat(m.decode, M),
            U[k].reshape(-1, U.shape[-1]),
            c[k].reshape(-1, U.shape[-1]),
            c[k + 1].reshape(-1, U.shape[-1]),
        ).view(M, -1)
        u = U[k].detach().requires_grad_()
        out = f(u)
        J = torch.stack(
            [
                torch.autograd.grad(out[..., i].sum(), u, retain_graph=True)[0]
                for i in range(out.shape[-1])
            ],
            -2,
        )  # (M, B, D_out, D_in)
        p = (J @ c[k][..., None])[..., 0]
        x = U[k + 1].detach().requires_grad_()
        (gr,) = torch.autograd.grad(m.decode(x).sum(), x)
        (g,) = torch.autograd.grad(m.decode(f(x)).sum(), x)
        cn = c[k + 1]
        P = (
            torch.eye(cn.shape[-1], dtype=cn.dtype)
            - cn[..., :, None] * gr[..., None, :] / ((gr * cn).sum(-1)[..., None, None])
        )
        slow = (g[..., None, :] @ P @ p[..., None])[..., 0, 0]
        err_m = max(err_m, (fast - slow).abs().max().item())
    assert err_m < 1e-8, f"memory_path differs from reverse mode: {err_m:.2e}"
    return {"dynamics_max_err": err_f, "memory_path_max_err": err_m}


def mse_condition(name, system, v):
    """Seeds and steps k that count: (M, K_MAX - 1) booleans, new and original conditions."""
    r = json.loads((RESULTS / f"{name}_C.json").read_text())
    mse = np.array(r["mse_k_seed"])  # column j: k = j + 1
    if system is None:
        ok = mse <= MSE_HENON
        return ok[:, :-1] & ok[:, 1:], None, {}
    s = np.stack([v[:, 1].numpy(), v[:, 0].numpy()], 1)
    true_mse = np.array(
        [
            np.mean((v[:, 1 + k].numpy() - s @ companion_power(system, k)[0]) ** 2)
            for k in range(1, train.K_MAX + 1)
        ]
    )
    ok = mse - true_mse <= MSE_AR2
    old = mse - np.array(r["floor_window_k"]) <= MSE_AR2
    return (
        ok[:, :-1] & ok[:, 1:],
        old[:, :-1] & old[:, 1:],
        {"true_predictor_mse_k": true_mse.tolist()},
    )


def measure(name, system, n_windows):
    truth, tol, last = SPEC[name]
    steps = last + 2  # m_k needs u_{k+1} and c_{k+1}
    M = len(train.SEEDS)
    m = load(name)
    _, v = train.data(system)
    v = v.double()
    counts, counts_old, extra = mse_condition(name, system, v)
    S_all = true_jacobians(name, system, v, steps)
    checks = check(m, v, S_all)
    vs, S = v[:n_windows], S_all[:, :n_windows]
    U, c, c2 = code_vectors(m, vs, S)
    gr = grad_r(m, U)

    def f(u):
        return m.step(u, False)

    D = U.shape[-1]
    ks = list(range(last + 1))
    per = {key: [] for key in ("m", "m_reg", "write", "read", "cos_wr", "small_cos")}
    for k in ks:
        mk = memory_path(
            flat(f, M),
            flat(m.decode, M),
            U[k].reshape(-1, D),
            c[k].reshape(-1, D),
            c[k + 1].reshape(-1, D),
        ).view(M, -1)
        per["m"].append(mk.median(1).values)
        # descriptive: c_k from a regression of u_k on (y_{t+k}, y_{t+k-1}) per seed
        regs = []
        for j in (k, k + 1):
            X = torch.stack([torch.ones_like(vs[:, 0]), vs[:, 1 + j], vs[:, j]], 1)
            regs.append(
                torch.linalg.lstsq(X[None].expand(M, -1, -1), U[j]).solution[:, 1]
            )
        mr = memory_path(
            flat(f, M),
            flat(m.decode, M),
            U[k].reshape(-1, D),
            regs[0][:, None].expand(-1, vs.shape[0], -1).reshape(-1, D),
            regs[1][:, None].expand(-1, vs.shape[0], -1).reshape(-1, D),
        ).view(M, -1)
        per["m_reg"].append(mr.median(1).values)
        # descriptive: write P J_f c_k, read P^T g_{k+1}, their norms and cosine
        _, p = torch.func.jvp(f, (U[k],), (c[k],))
        x = U[k + 1].detach().requires_grad_()
        (g,) = torch.autograd.grad(m.decode(f(x)).sum(), x)
        cn, gn = c[k + 1], gr[k + 1]
        den = (gn * cn).sum(-1, keepdim=True)
        write = p - cn * (gn * p).sum(-1, keepdim=True) / den
        read = g - gn * (cn * g).sum(-1, keepdim=True) / den
        per["write"].append(write.norm(dim=-1).median(1).values)
        per["read"].append(read.norm(dim=-1).median(1).values)
        per["cos_wr"].append(torch.cosine_similarity(write, read, -1).median(1).values)
        per["small_cos"].append(
            torch.cosine_similarity(gn, cn, -1).abs() < COS_MIN
        )  # (M, B)

    rows, failed = [], []
    for i, k in enumerate(ks):
        counted = torch.from_numpy(counts[:, k])
        mk = per["m"][i]
        row = {
            "k": k,
            "group": "A" if k in GROUP_A else "B",
            "counted_seeds": int(counted.sum()),
        }
        row["m_seed"] = mk.tolist()
        if counted.any():
            med = mk[counted].median().item()
            n_wide = int(((mk - truth).abs() <= 2 * tol)[counted].sum())
            frac = per["small_cos"][i][counted].double().mean().item()
            ok = abs(med - truth) <= tol and n_wide >= MIN_SEEDS and frac <= COS_FRAC
            row |= {
                "median": med,
                "seeds_within_2tol": n_wide,
                "small_cos_frac": frac,
                "pass": ok,
            }
            if not ok:
                failed.append(k)
        if counts_old is not None:
            row["counted_seeds_original_condition"] = int(counts_old[:, k].sum())
        rows.append(row)
    any_counted = any("pass" in r for r in rows)
    verdict = (
        ("refuted" if failed else "validated") if any_counted else "no counted step"
    )

    cond = torch.linalg.cond(S[: last + 2])
    descriptive = {
        "m_reg_seed_k": torch.stack(per["m_reg"], 1).tolist(),
        "write_norm_seed_k": torch.stack(per["write"], 1).tolist(),
        "read_norm_seed_k": torch.stack(per["read"], 1).tolist(),
        "cos_write_read_seed_k": torch.stack(per["cos_wr"], 1).tolist(),
        "cond_true_jacobian_k": cond.median(-1).values.tolist(),
        # correctness of c_k: grad r(u_k) . c_k ~ 1 and grad r(u_k) . c2_k ~ 0
        "read_of_c_k_median": (gr * c)
        .sum(-1)
        .median(-1)
        .values.median(-1)
        .values.tolist(),
        "read_of_c2_k_median": (gr * c2)
        .sum(-1)
        .median(-1)
        .values.median(-1)
        .values.tolist(),
    }
    return {
        "system": name,
        "truth": truth,
        "tolerance": tol,
        "n_windows": vs.shape[0],
        "checks": checks,
        "steps": rows,
        "failed_steps": failed,
        "verdict": verdict,
        "descriptive": descriptive,
        **extra,
    }


def main():
    n_windows = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1] else None
    torch.set_num_threads(int(sys.argv[2]) if len(sys.argv) > 2 else 4)
    start, t0 = datetime.now(UTC).isoformat(), time.time()
    results = {}
    for name, system in train.SYSTEMS:
        r = measure(name, system, n_windows)
        results[name] = r
        print(
            f"\n{name}: truth {r['truth']}, tolerance ±{r['tolerance']}, {r['n_windows']} windows, checks {r['checks']}"
        )
        print(
            " k grp seeds  median  within2tol  |cos|<0.1  pass  (seeds, original condition)"
        )
        for row in r["steps"]:
            line = f"{row['k']:2d}  {row['group']}   {row['counted_seeds']:2d}"
            if "pass" in row:
                line += f"  {row['median']:+.4f}  {row['seeds_within_2tol']:5d}      {row['small_cos_frac']:.3f}    {row['pass']}"
            if "counted_seeds_original_condition" in row:
                line += f"  ({row['counted_seeds_original_condition']})"
            print(line)
        d = r["descriptive"]
        print(" read of c_k (~1)", np.round(d["read_of_c_k_median"], 3).tolist())
        print(" read of c2_k (~0)", np.round(d["read_of_c2_k_median"], 3).tolist())
        print(
            f" verdict: {r['verdict']}",
            f"(failed steps {r['failed_steps']})" if r["failed_steps"] else "",
        )
    overall = [r["verdict"] for r in results.values()]
    results["verdict"] = (
        "refuted"
        if "refuted" in overall
        else "validated"
        if "validated" in overall
        else "no counted step"
    )
    results["meta"] = {
        **git_state(),
        **environment("cpu"),
        "start": start,
        "duration_s": time.time() - t0,
        "n_windows_arg": n_windows,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, indent=2))
    print(f"\noverall: {results['verdict']}  ({time.time() - t0:.0f} s, {OUT})")


if __name__ == "__main__":
    main()
