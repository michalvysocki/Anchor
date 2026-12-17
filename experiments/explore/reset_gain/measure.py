"""
Measurement and verdict of the reset-gain pilot (README.md in this
directory, sections "Measure", "Predictions", "Supplement", "Gate design"):
Z_{k,1}, its alignment and size terms, nu_k and the descriptive quantities
on the saved C and CL models, per seed, in float64; the verdict follows the
README thresholds.

Before any result: (a) the per-seed maps used here reproduce the ensemble's
encoding, rollout and read; (b) |Z_0| <= 1e-8 for every job and seed;
(c) for ar2, the gate's base model through this code reproduces
results/gate_run3.json. If a check fails, nothing is written.

Usage: uv run python -u experiments/explore/reset_gain/measure.py [threads]
MEASURE_SMOKE=1: 300 windows and 2 seeds, output to MEASURE_OUT; prints
only the checks and shapes, no Z, no nu, no verdict.
MEASURE_OUT (default ./results/measure.json) is the output file.
"""

import importlib.util
import json
import os
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


train = _load("train", HERE / "train.py")
gate = _load("gate", HERE / "gate.py")

from anchor.diagnostics import novelty, reset_gain
from anchor.tracking import environment, git_state

RESULTS = HERE / "results"
OUT = Path(os.environ.get("MEASURE_OUT", str(RESULTS / "measure.json")))
SMOKE = os.environ.get("MEASURE_SMOKE") == "1"
N_SMOKE, SEEDS_SMOKE = 300, 2
TOL = 1e-8
N_S = 20_000  # states in S, equally from each j < K (as in the gate)
GRID_SD = 6.0  # grid for y*: +-6 standard deviations of y
MIN_SEEDS, REL_MAIN, NU_MIN, RHO_MAX = 8, 0.25, 0.25, -0.1
N_BOOT = 10_000
N_GRID = 20_001  # grid points for y* (2001 missed close root pairs; README "Measurement smoke")
CHUNK = 1000  # windows per call of reset_gain (memory of the (windows, grid) table)


def load(name, variant, K):
    m = train.model(variant, K)
    m.load_state_dict(
        torch.load(RESULTS / "models" / f"{name}_{variant}_K{K}.pt", map_location="cpu")
    )
    return m.double().requires_grad_(False)


def mlp(net, s):
    """Seed s of an ensemble MLP as a map on (B, n_in)."""

    def g(x):
        for i, layer in enumerate(net.layers):
            x = x @ layer.weight[s] + layer.bias[s]
            if i < len(net.layers) - 1:
                x = torch.tanh(x)
        return x

    return g


def maps(m, s):
    """(phi, f, r) of seed s: phi on (B,), f on (B, D), r on (B, D) -> (B,)."""
    enc, dyn, dec = mlp(m.enc, s), mlp(m.dyn, s), mlp(m.dec, s)
    return (lambda y: enc(y[:, None])), (lambda u: u + dyn(u)), (lambda u: dec(u)[:, 0])


def rollout(f, u, k):
    for _ in range(k):
        u = f(u)
    return u


def check_maps(m, v, n_seeds, steps):
    """(a): per-seed maps against the ensemble on 256 windows."""
    w = v[None, :256].expand(len(train.SEEDS), -1, -1)
    z = m.encode(w, 0)
    us = [z, *m.rollout(z, steps)]
    err = 0.0
    for s in range(n_seeds):
        phi, f, r = maps(m, s)
        u = phi(v[:256, 0])
        for k in range(steps + 1):
            err = max(err, (u - us[k][s]).abs().max().item())
            err = max(err, (r(u) - m.decode(us[k])[s]).abs().max().item())
            u = f(u)
    assert err < 1e-6, f"per-seed maps differ from the ensemble: {err:.2e}"
    return err


def reference_set(phi, f, train_y, K, gen):
    """N_S training states u_j, j < K, equally from each j."""
    per = N_S // K
    out = []
    for j in range(K):
        u = rollout(f, phi(train_y), j)
        out.append(u[torch.randperm(len(u), generator=gen)[:per]])
    return torch.cat(out)


def ranks(x):
    r = torch.empty_like(x)
    r[x.argsort()] = torch.arange(len(x), dtype=x.dtype)
    return r


def spearman(a, b):
    ra, rb = ranks(a), ranks(b)
    ra, rb = ra - ra.mean(), rb - rb.mean()
    return ((ra * rb).sum() / (ra.norm() * rb.norm())).item()


def reset_gain_chunked(f, r, phi, u, y, j, grid):
    """reset_gain over chunks of windows; per-window outputs concatenated, means weighted."""
    parts = [
        reset_gain(f, r, phi, uc, yc, j, grid)
        for uc, yc in zip(u.split(CHUNK), y.split(CHUNK), strict=True)
    ]
    n = torch.tensor([len(p["contribution"]) for p in parts], dtype=u.dtype)
    out = {
        key: torch.cat([p[key] for p in parts])
        for key in (
            "contribution",
            "remainder",
            "read_shift",
            "several_roots",
            "no_root",
            "y_star",
        )
    }
    out["z"] = out["contribution"].mean()
    for key in ("alignment", "size"):
        out[key] = (torch.stack([p[key] for p in parts]) * n).sum() / n.sum()
    return out


def measure_seed(phi, f, r, v, train_y, K, grid):
    """Per k = 0..K+2: Z and descriptive quantities; nu_k per window; contributions."""
    steps = K + 3
    gen = torch.Generator().manual_seed(0)
    S = reference_set(phi, f, train_y, K, gen)
    rows, us, contrib = [], [], []
    u = phi(v[:, 0])
    for k in range(steps):
        out = reset_gain_chunked(f, r, phi, u, v[:, k + 1], 1, grid)
        ref = u - out["remainder"]
        single = ~out["several_roots"] & ~out["no_root"]
        rows.append(
            {
                "k": k,
                "z": out["z"].item(),
                "alignment": out["alignment"].item(),
                "size": out["size"].item(),
                "several_roots": out["several_roots"].double().mean().item(),
                "no_root": out["no_root"].double().mean().item(),
                "read_shift_abs_mean": out["read_shift"].abs().mean().item(),
                "remainder_norm_mean": out["remainder"].norm(dim=-1).mean().item(),
                "mismatch_norm_mean": (phi(r(u)) - ref).norm(dim=-1).mean().item(),
                "state_rms": u.square().mean().sqrt().item(),
                # descriptive (README "Measurement smoke"): reference observation vs prediction
                "ystar_minus_read_abs_mean": (out["y_star"] - r(u)).abs().mean().item(),
                # descriptive (README "Measurement smoke"): Z over windows with one solution
                "single_root_share": single.double().mean().item(),
                "z_single_root": out["contribution"][single].mean().item()
                if single.any()
                else None,
            }
        )
        us.append(u)
        contrib.append(out["contribution"])
        u = f(u)
    nu = novelty(torch.cat(us), S).view(steps, -1)
    for k, row in enumerate(rows):
        row["nu_median"] = nu[k].median().item()
    return rows, nu, contrib


def check_gate(K):
    """(c): the gate's base model through measure_seed's call reproduces gate_run3.json."""
    ref = json.loads((RESULTS / "gate_run3.json").read_text())[f"K{K}"]["models"]
    val = gate.spans(gate.draw(gate.N_VAL_TRAJ, 1), K + 4)
    base = gate.models(K)["base"]
    err = 0.0
    u = gate.phi(val[:, 0])
    for k, row in enumerate(ref["base_plain"]):
        z = reset_gain(base, gate.r, gate.phi, u, val[:, k + 1], 1, gate.GRID)["z"]
        err = max(err, abs(z.item() - row["z"]))
        u = base(u)
    assert err < 1e-12, f"gate base model not reproduced: {err:.2e}"
    return err


def optimal_reference(v, K, grid):
    """ar2: Z of the optimal predictor (the gate's base model) on these windows."""
    base = gate.models(K)["base"]
    out, u = [], gate.phi(v[:, 0])
    for k in range(K + 3):
        out.append(
            reset_gain_chunked(base, gate.r, gate.phi, u, v[:, k + 1], 1, grid)[
                "z"
            ].item()
        )
        u = base(u)
    return out


def boot(x, gen):
    """95% percentile interval of the mean over seeds, per column of x (seeds, k)."""
    idx = torch.randint(0, x.shape[0], (N_BOOT, x.shape[0]), generator=gen)
    means = x[idx].mean(1)
    return means.quantile(0.025, 0).tolist(), means.quantile(0.975, 0).tolist()


def verdict(K, zc, zcl, nuc, nucl, rho):
    """Thresholds of the README for one system and K; arrays (seeds, k = 0..K+2)."""
    inside, after = slice(1, K), slice(K, K + 3)
    d = zcl - zc
    contrast = d[:, after].mean(1) - d[:, inside].mean(1)
    aux = zc[:, inside].mean(1)
    aux_pass = int((aux > 0).sum()) >= MIN_SEEDS
    main_bar = REL_MAIN * aux.median().item()
    main_pass = (
        aux_pass
        and int((contrast > 0).sum()) >= MIN_SEEDS
        and contrast.median().item() >= main_bar
    )
    nu_c = nuc[:, after].mean(1) - nuc[:, inside].mean(1)
    nu_cl = nucl[:, after].mean(1) - nucl[:, inside].mean(1)
    nu_contrast = nu_c - nu_cl
    nu_pass = (
        int((nu_contrast > 0).sum()) >= MIN_SEEDS
        and nu_contrast.median().item() >= NU_MIN
    )
    rho = torch.tensor(rho)
    link_pass = int((rho < 0).sum()) >= MIN_SEEDS and rho.median().item() <= RHO_MAX
    levels = {
        "harm": bool(main_pass),  # C-specific harm beyond K (main with auxiliary)
        "explained_by_novelty": bool(main_pass and nu_pass and link_pass),
    }
    return {
        "levels": levels,
        "main": {
            "contrast_seed": contrast.tolist(),
            "positive_seeds": int((contrast > 0).sum()),
            "median": contrast.median().item(),
            "bar": main_bar,
            "pass": bool(main_pass),
        },
        "auxiliary": {
            "mean_zc_inside_seed": aux.tolist(),
            "positive_seeds": int((aux > 0).sum()),
            "pass": bool(aux_pass),
        },
        "novelty": {
            "contrast_seed": nu_contrast.tolist(),
            "positive_seeds": int((nu_contrast > 0).sum()),
            "median": nu_contrast.median().item(),
            "pass": bool(nu_pass),
        },
        "link": {
            "spearman_seed": rho.tolist(),
            "negative_seeds": int((rho < 0).sum()),
            "median": rho.median().item(),
            "pass": bool(link_pass),
        },
    }


def main():
    torch.set_num_threads(int(sys.argv[1]) if len(sys.argv) > 1 else 4)
    start, t0 = datetime.now(UTC).isoformat(), time.time()
    n_seeds = SEEDS_SMOKE if SMOKE else len(train.SEEDS)
    checks = {"gate_base_max_err": {K: check_gate(K) for K in train.KS}}
    print("check (c) gate base model reproduced:", checks["gate_base_max_err"])
    jobs, z0, grids = {}, 0.0, {}
    for name, system in train.SYSTEMS:
        data_train, v = train.data(system)
        data_train, v = data_train.double(), v.double()
        if SMOKE:
            v = v[:N_SMOKE]
        lim = GRID_SD * data_train[0, :, 0].std().item()
        grid = grids[name] = torch.linspace(-lim, lim, N_GRID, dtype=torch.float64)
        for K in train.KS:
            for variant in train.VARIANTS:
                key = f"{name}_{variant}_K{K}"
                m = load(name, variant, K)
                err = check_maps(m, v, n_seeds, K + 3)
                seeds = []
                for s in range(n_seeds):
                    phi, f, r = maps(m, s)
                    rows, nu, contrib = measure_seed(
                        phi, f, r, v, data_train[s, :, 0], K, grid
                    )
                    z0 = max(z0, abs(rows[0]["z"]))
                    rho = spearman(contrib[K], nu[K])
                    seeds.append(
                        {"seed": train.SEEDS[s], "rows": rows, "spearman_K": rho}
                    )
                jobs[key] = {"maps_max_err": err, "grid_limit": lim, "seeds": seeds}
                print(
                    f"{key}: check (a) {err:.1e}; {len(seeds)} seeds x {len(rows)} steps"
                    f" x {v.shape[0]} windows; |S| = {N_S // K * K}",
                    flush=True,
                )
    print(f"check (b) max |Z_0| = {z0:.1e} (tolerance {TOL:.0e})")
    assert z0 <= TOL, "|Z_0| above tolerance: nothing is written"
    checks["z0_max"] = z0

    result = {"checks": checks, "jobs": jobs, "verdict": {}, "descriptive": {}}
    gen = torch.Generator().manual_seed(0)
    for name, system in train.SYSTEMS:
        for K in train.KS:

            def arr(variant, field, name=name, K=K):
                seeds = jobs[f"{name}_{variant}_K{K}"]["seeds"]
                return torch.tensor([[row[field] for row in s["rows"]] for s in seeds])

            zc, zcl = arr("C", "z"), arr("CL", "z")
            nuc, nucl = arr("C", "nu_median"), arr("CL", "nu_median")
            rho = [s["spearman_K"] for s in jobs[f"{name}_C_K{K}"]["seeds"]]
            result["verdict"][f"{name}_K{K}"] = verdict(K, zc, zcl, nuc, nucl, rho)
            desc = {}
            for label, x in (("z_C", zc), ("z_CL", zcl), ("d", zcl - zc)):
                lo, hi = boot(x, gen)
                desc[label] = {"mean": x.mean(0).tolist(), "lo": lo, "hi": hi}
            if system is not None:
                _, v = train.data(system)
                v = v.double()[: N_SMOKE if SMOKE else None]
                desc["z_optimal_predictor"] = optimal_reference(v, K, grids[name])
            # first k with median D_k over seeds >= REL_MAIN x median mean Z_C inside
            # (README "Clarification"), descriptive
            bar = result["verdict"][f"{name}_K{K}"]["main"]["bar"]
            med = (zcl - zc).median(0).values
            hits = [k for k in range(1, len(med)) if med[k].item() >= bar]
            desc["first_k_d_above_bar"] = hits[0] if hits else None
            result["descriptive"][f"{name}_K{K}"] = desc
    v_ = result["verdict"]
    for label, K in (("main_test_K4", 4), ("replication_K6", 6)):
        result[label] = {
            level: all(v_[f"{n}_K{K}"]["levels"][level] for n, _ in train.SYSTEMS)
            for level in ("harm", "explained_by_novelty")
        }
    result["meta"] = {
        **git_state(),
        **environment("cpu"),
        "smoke": SMOKE,
        "start": start,
        "duration_s": time.time() - t0,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2))
    print(f"written {OUT} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
