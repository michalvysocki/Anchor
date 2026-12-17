"""
Training of the reset-gain pilot (README.md in this directory): C and CL with
horizons 2..K (c_vs_cl.ArmModels; at K = 4 the loss of horizon.TargetModels),
L = 1, kappa = 1, seeds 400-409, the horizon pilot's recipe, on Hénon (data of
e03) and AR(2) (radius 0.9, angle pi/6, generator tag 52), K = 4 and 6.
Models are saved for the measurement step; a finished job (its .pt exists)
is skipped. Only losses and validation MSE are printed: no Z, no novelty.

Usage: uv run python -u experiments/explore/reset_gain/train.py [job] [threads]
PILOT_STEPS (default 30000) and PILOT_OUT (default ./results) as in the
horizon pilot.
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


def _load(name, folder):
    spec = importlib.util.spec_from_file_location(
        name, HERE.parent / folder / "pilot.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


horizon = _load("horizon", "horizon")
c_vs_cl = _load("c_vs_cl", "c_vs_cl")

# design and run are e03 modules, on sys.path through the horizon pilot
from design import LEN_TRAJ, N_TRAJ, N_VAL_TRAJ
from run import Data

from anchor.ensemble import EnsembleAdam
from anchor.envs.lgssm import ar2, observation_autocovariance, sample_observations
from anchor.tracking import environment, git_state

OUT = Path(os.environ.get("PILOT_OUT", str(HERE / "results")))
SYSTEMS = (("henon", None), ("ar2", ar2(0.9, np.pi / 6, 1.0)))
VARIANTS = ("C", "CL")
KS = (4, 6)
PAST = 1
KAPPA = 1.0
SEEDS = tuple(range(400, 410))
K_MAX = horizon.K_MAX
EVAL_K = 10  # validation MSE reported for k = 1..EVAL_K
# generator tag for the AR data: new, no draw shared with e02, e03 or earlier
# pilots (50, 51); the gate used the training draw of seed 400
AR_TAG = 52


def spans(series: np.ndarray, span: int) -> torch.Tensor:
    """All windows of `span` consecutive values, (n, span)."""
    idx = np.arange(series.shape[1] - span + 1)[:, None] + np.arange(span)
    return torch.tensor(series[:, idx].reshape(-1, span), dtype=torch.float32)


def ar_data(system):
    """Training windows per seed and long validation windows, in units of sqrt(Var(y))."""
    scale = np.sqrt(observation_autocovariance(system, 1)[0])

    def draw(n, *key):
        rng = np.random.default_rng([AR_TAG, *key])
        return sample_observations(system, n, LEN_TRAJ, rng) / scale

    train = torch.stack(
        [
            spans(draw(N_TRAJ["large"], 0, s), PAST + horizon.SIZES.eval_horizon)
            for s in SEEDS
        ]
    )
    return train, spans(draw(N_VAL_TRAJ, 1), PAST + K_MAX)


def data(system):
    """(training windows per seed, long validation windows) of one system."""
    if system is None:
        return Data(KAPPA, PAST, "large", list(SEEDS)).train, horizon.long_validation(
            KAPPA, PAST
        )
    return ar_data(system)


def model(variant, K):
    return c_vs_cl.ArmModels(variant, tuple(range(2, K + 1)), False, SEEDS)


def train(variant, K, data_train):
    """The training loop of the horizon pilot, with horizons 2..K and seeds 400-409."""
    m = model(variant, K)
    n_models = len(SEEDS)
    opt = EnsembleAdam(m.model_parameters(), torch.full((n_models,), horizon.LR))
    gen = torch.Generator().manual_seed(17)
    lam = torch.full((n_models,), horizon.LAM)
    n = data_train.shape[1]
    for step in range(1, horizon.STEPS + 1):
        if step == int(0.8 * horizon.STEPS):
            opt.lr = opt.lr * 0.1
        idx = torch.randint(0, n, (n_models, horizon.BATCH), generator=gen)
        w = data_train[torch.arange(n_models)[:, None], idx]
        loss, _ = m.losses(w, lam)
        loss.sum().backward()
        opt.step()
        opt.zero_grad()
    return m, loss.detach()


@torch.no_grad()
def predictions(m, v):
    """Rollout predictions of y_{t+k}, k = 1..EVAL_K, per seed: (M, B, EVAL_K)."""
    w = v[None].expand(len(SEEDS), -1, -1)
    us = m.rollout(m.encode(w, 0), EVAL_K)
    return torch.stack([m.decode(u) for u in us], -1)


def validation_mse(m, v):
    """Rollout MSE per seed and k, (M, EVAL_K), in units of Var(y)."""
    return (predictions(m, v) - v[:, PAST : PAST + EVAL_K]).pow(2).mean(1)


def check_recipe(data_train):
    """At K = 4, ArmModels gives the loss of horizon.TargetModels on the same weights."""
    w = data_train[:, :256]
    lam = torch.ones(len(SEEDS))
    for variant in VARIANTS:
        a = model(variant, 4)
        b = horizon.TargetModels(variant, PAST, SEEDS)
        b.load_state_dict(a.state_dict())
        la, lb = a.losses(w, lam)[0], b.losses(w, lam)[0]
        assert torch.allclose(la, lb, atol=1e-6), f"{variant}: {la} vs {lb}"


def main():
    torch.set_num_threads(int(sys.argv[2]) if len(sys.argv) > 2 else 2)
    only = sys.argv[1] if len(sys.argv) > 1 else ""
    (OUT / "models").mkdir(parents=True, exist_ok=True)
    for name, system in SYSTEMS:
        data_train, v = data(system)
        assert data_train.shape[0] == len(SEEDS)
        assert data_train.shape[-1] >= PAST + max(KS), "windows too short for K"
        check_recipe(data_train)
        for K in KS:
            for variant in VARIANTS:
                key = f"{name}_{variant}_K{K}"
                path = OUT / "models" / f"{key}.pt"
                if only not in key or path.exists():
                    continue
                start, t0 = datetime.now(UTC).isoformat(), time.time()
                m, loss = train(variant, K, data_train)
                state = {k: t.detach().cpu() for k, t in m.state_dict().items()}
                torch.save(state, path)
                again = model(variant, K)
                again.load_state_dict(torch.load(path, map_location="cpu"))
                mse = validation_mse(m, v)
                assert torch.equal(mse, validation_mse(again, v)), "reload differs"
                r = {
                    "system": name,
                    "variant": variant,
                    "K": K,
                    "horizons": list(range(2, K + 1)),
                    "past": PAST,
                    "kappa": KAPPA,
                    "seeds": list(SEEDS),
                    "steps": horizon.STEPS,
                    "final_loss_seed": loss.tolist(),
                    "n_val_windows": v.shape[0],
                    "mse_k_seed": mse.tolist(),
                    **git_state(),
                    **environment("cpu"),
                    "start": start,
                    "duration_s": time.time() - t0,
                }
                (OUT / f"{key}.json").write_text(json.dumps(r, indent=2))
                print(
                    f"{key}: final loss {loss.mean():.4f}"
                    f"  MSE k<=K {mse[:, :K].mean():.4f}"
                    f"  ({time.time() - t0:.0f} s)",
                    flush=True,
                )


if __name__ == "__main__":
    main()
