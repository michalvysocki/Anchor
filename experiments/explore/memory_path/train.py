"""
Training of the memory-path validation pilot (README.md in this directory):
variant C of the horizon pilot at L = 2, kappa = 1, on Hénon (data of e03)
and AR(2) (radius 0.9, angle pi/6, generator tag 51). Models are saved for
the measurement step; a finished system (its .pt exists) is skipped.

Usage: uv run python -u experiments/explore/memory_path/train.py [system] [threads]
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
_spec = importlib.util.spec_from_file_location(
    "horizon", HERE.parent / "horizon" / "pilot.py"
)
horizon = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(horizon)

# design and run are e03 modules, on sys.path through the horizon pilot
from design import LEN_TRAJ, N_TRAJ, N_VAL_TRAJ
from run import Data

from anchor.ensemble import EnsembleAdam
from anchor.envs.lgssm import (
    ar2,
    observation_autocovariance,
    optimal_mse,
    sample_observations,
)
from anchor.tracking import environment, git_state

OUT = Path(os.environ.get("PILOT_OUT", str(HERE / "results")))
SYSTEMS = (("henon", None), ("ar2", ar2(0.9, np.pi / 6, 1.0)))
VARIANT = "C"
PAST = 2
KAPPA = 1.0
SEEDS = horizon.SEEDS
K_MAX = horizon.K_MAX
# generator tag for the AR data: new, no draw shared with e02, e03 or the
# off-curve pilot (50)
AR_TAG = 51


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


def train(data_train):
    """The training loop of the horizon pilot, with a window of PAST."""
    m = horizon.TargetModels(VARIANT, PAST, SEEDS)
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
    return m


@torch.no_grad()
def predictions(m, v):
    """Rollout predictions of y_{t+k}, k = 1..K_MAX, per seed: (M, B, K_MAX)."""
    w = v[None].expand(len(SEEDS), -1, -1)
    us = m.rollout(m.encode(w, 0), K_MAX)
    return torch.stack([m.decode(u) for u in us], -1)


def validation_mse(m, v):
    """Rollout MSE per seed and k, (M, K_MAX), in units of Var(y)."""
    ys = v[:, PAST : PAST + K_MAX]
    return (predictions(m, v) - ys).pow(2).mean(1)


def main():
    torch.set_num_threads(int(sys.argv[2]) if len(sys.argv) > 2 else 2)
    only = sys.argv[1] if len(sys.argv) > 1 else ""
    (OUT / "models").mkdir(parents=True, exist_ok=True)
    for name, system in SYSTEMS:
        key = f"{name}_{VARIANT}"
        model_path = OUT / "models" / f"{key}.pt"
        if only not in key or model_path.exists():
            continue
        start, t0 = datetime.now(UTC).isoformat(), time.time()
        data_train, v = data(system)
        m = train(data_train)
        torch.save({k: t.detach().cpu() for k, t in m.state_dict().items()}, model_path)
        mse = validation_mse(m, v)
        r = {
            "system": name,
            "variant": VARIANT,
            "past": PAST,
            "kappa": KAPPA,
            "seeds": list(SEEDS),
            "steps": horizon.STEPS,
            "n_val_windows": v.shape[0],
            "mse_k_seed": mse.tolist(),
            **git_state(),
            **environment("cpu"),
            "start": start,
            "duration_s": time.time() - t0,
        }
        if system is not None:
            r["floor_window_k"] = optimal_mse(system, K_MAX, history=PAST).tolist()
        (OUT / f"{key}.json").write_text(json.dumps(r, indent=2))
        print(
            f"{key}: MSE k=1..4 {mse[:, :4].mean():.4f}  k=5..10 {mse[:, 4:10].mean():.4f}"
            f"  max over seeds and k<=10 {mse[:, :10].max():.4f}"
            f"  ({time.time() - t0:.0f} s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
