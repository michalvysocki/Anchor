import numpy as np
import pytest
import torch

from anchor.diagnostics import memory_path, novelty, reset_gain
from anchor.envs.lgssm import ar2, observation_autocovariance, sample_observations

# AR(2) of e02 and the memory_path pilot (radius 0.9, angle pi/6), and a
# second pair with a memory coefficient of the other sign
PHIS = [(1.5588457268119897, -0.81), (0.6, 0.3)]


def linear_model(phi):
    """
    Latent u = M s of the state s = (y_k, y_{k-1}, w), w a coordinate nothing
    reads; M is fixed, invertible and not orthogonal, so the code vector
    M e1 is not parallel to the gradient of the decoder.
    """

    g = torch.Generator().manual_seed(0)
    M = torch.eye(3, dtype=torch.float64) + torch.randn(
        3, 3, generator=g, dtype=torch.float64
    )
    A = torch.tensor(
        [[phi[0], phi[1], 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.5]], dtype=torch.float64
    )
    M_inv = torch.linalg.inv(M)
    F = M @ A @ M_inv
    read = M_inv[0]  # r(u) = e1^T M^{-1} u

    def f(u):
        return u @ F.T

    def r(u):
        return u @ read

    u = torch.randn(5, 3, generator=g, dtype=torch.float64)
    c = (M[:, 0]).expand(5, 3)  # d u / d y_k at fixed y_{k-1}, w
    return f, r, u, c, F, read


@pytest.mark.parametrize("phi", PHIS)
def test_memory_path_recovers_memory_coefficient(phi):
    f, r, u, c, _, _ = linear_model(phi)
    m = memory_path(f, r, u, c, c)
    assert m.shape == (5,)
    assert torch.allclose(m, torch.full_like(m, phi[1]), atol=1e-10)


@pytest.mark.parametrize("phi", PHIS)
def test_orthogonal_projection_would_fail(phi):
    """The case separates the projections: an orthogonal one misses phi_2."""
    _, _, _, c, F, read = linear_model(phi)
    g = F.T @ read  # gradient of r o f
    v = read / read.norm()
    orthogonal = g @ (F @ c[0]) - (g @ v) * (v @ (F @ c[0]))
    assert abs(orthogonal.item() - phi[1]) > 0.1


def random_rollout(n_in, steps=6, latent=16, batch=50):
    """
    Untrained nonlinear model (tanh MLPs, float64) whose latent is a function
    of an n_in-dimensional input s_0: f, r, the rollout states U
    (steps + 1, B, latent) and their derivatives D = d u_k / d s_0
    (steps + 1, B, latent, n_in).
    """

    g = torch.Generator().manual_seed(n_in)

    def mlp(i, o):
        w1 = torch.randn(i, 32, generator=g, dtype=torch.float64) / i**0.5
        w2 = torch.randn(32, o, generator=g, dtype=torch.float64) / 32**0.5 * 0.9
        return lambda x: torch.tanh(x @ w1) @ w2

    enc, dyn, dec = mlp(n_in, latent), mlp(latent, latent), mlp(latent, 1)

    def f(u):
        return u + dyn(u)

    def r(u):
        return dec(u)[..., 0]

    def states(s):
        us = [enc(s)]
        for _ in range(steps):
            us.append(f(us[-1]))
        return torch.stack(us)

    s0 = torch.randn(batch, n_in, generator=g, dtype=torch.float64)
    eye = torch.eye(n_in, dtype=torch.float64)
    D = torch.stack(
        [
            torch.func.jvp(states, (s0,), (eye[i].expand(batch, n_in),))[1]
            for i in range(n_in)
        ],
        -1,
    )
    return f, r, states(s0), D


def test_memory_path_is_beta_for_a_two_dim_input():
    """
    At L = 2 (latent a function of a 2-D s_0), with code vectors defined by the
    model's own prediction gradients G_j = d yhat_j / d s_0, m_k is the memory
    coefficient beta of G_{k+2} = alpha G_{k+1} + beta G_k: the latent geometry
    cancels (README of experiments/explore/memory_path, "Closing").
    """

    f, r, U, D = random_rollout(2)

    def grad_r(u):
        x = u.detach().requires_grad_()
        return torch.autograd.grad(r(x).sum(), x)[0]

    G = torch.stack([(grad_r(U[j])[..., None] * D[j]).sum(-2) for j in range(len(U))])

    def code(k):
        basis = torch.stack([G[k], G[k - 1]], -2)  # rows: yhat_k, yhat_{k-1}
        return (D[k] @ torch.linalg.inv(basis))[..., 0]

    for k in range(1, 5):
        rows = torch.stack([G[k + 1], G[k]], -2)
        beta = torch.linalg.solve(rows.transpose(-1, -2), G[k + 2][..., None])[
            ..., 1, 0
        ]
        m = memory_path(f, r, U[k], code(k), code(k + 1))
        assert torch.allclose(m, beta, atol=1e-8, rtol=0)


def test_memory_path_vanishes_on_a_curve():
    """At L = 1 any code vector tangent to the curve of states gives m_k = 0."""
    f, r, U, D = random_rollout(1)
    g = torch.Generator().manual_seed(2)
    for k in range(5):
        lam = torch.randn(2, U.shape[1], 1, generator=g, dtype=torch.float64)
        m = memory_path(f, r, U[k], lam[0] * D[k, ..., 0], lam[1] * D[k + 1, ..., 0])
        assert torch.allclose(m, torch.zeros_like(m), atol=1e-12, rtol=0)


# -- reset gain (pilot experiments/explore/reset_gain)

GRID = torch.linspace(-6.0, 6.0, 2001, dtype=torch.float64)


def ar2_models(n_windows=4000, k_max=6):
    """
    Hand-built AR(2) models at L = 1 (README of the reset-gain pilot, "Gate"):
    phi(y) = (y, rho_1 y), r(u) = u_1, base f(u) = A u, null f(u) = phi(rho_1 r(u)).
    Returns phi, r, the two dynamics, rho_1 and observations (B, k_max + 2)
    starting at y_t, in units of sqrt(Var(y)).
    """

    system = ar2(0.9, np.pi / 6, 1.0)
    phi1, phi2 = system.phi
    rho1 = phi1 / (1 - phi2)
    A = torch.tensor([[phi1, phi2], [1.0, 0.0]], dtype=torch.float64)
    scale = np.sqrt(observation_autocovariance(system, 1)[0])
    obs = (
        sample_observations(system, n_windows, k_max + 2, np.random.default_rng(0))
        / scale
    )

    def phi(y):
        return torch.stack([y, rho1 * y], -1)

    def r(u):
        return u[..., 0]

    def base(u):
        return u @ A.T

    def null(u):
        return phi(rho1 * r(u))

    return phi, r, base, null, rho1, torch.from_numpy(obs)


def rollout(f, u, k):
    for _ in range(k):
        u = f(u)
    return u


@pytest.mark.parametrize("k", range(1, 6))
def test_reset_gain_null_model_has_no_memory(k):
    phi, r, _, null, _, y = ar2_models()
    u = rollout(null, phi(y[:, 0]), k)
    out = reset_gain(null, r, phi, u, y[:, k + 1], 1, GRID)
    assert out["remainder"].abs().max() < 1e-12
    assert abs(out["z"].item()) < 1e-12


@pytest.mark.parametrize("k", range(1, 6))
def test_reset_gain_base_model_matches_oracle(k):
    """The reset predicts rho_1 yhat_k, the rollout the conditional mean."""
    phi, r, base, _, rho1, y = ar2_models()
    u = rollout(base, phi(y[:, 0]), k)
    out = reset_gain(base, r, phi, u, y[:, k + 1], 1, GRID)
    e_reset = rho1 * r(u) - y[:, k + 1]
    e_roll = r(base(u)) - y[:, k + 1]
    oracle = e_reset.pow(2).mean() - e_roll.pow(2).mean()
    assert torch.allclose(out["z"], oracle, atol=1e-10, rtol=0)
    assert torch.allclose(out["alignment"] + out["size"], out["z"], atol=1e-12, rtol=0)
    assert out["z"] > 0
    assert not out["several_roots"].any() and not out["no_root"].any()


def test_reset_gain_is_zero_at_k0():
    phi, r, base, _, _, y = ar2_models()
    out = reset_gain(base, r, phi, phi(y[:, 0]), y[:, 1], 1, GRID)
    assert abs(out["z"].item()) < 1e-12


def test_reset_gain_reference_rules():
    """
    r(phi(y)) = y^2 has two roots for a positive read (the one with phi(y*)
    nearest to u_k is taken) and none for a negative one (the grid point
    with the nearest read is taken, which shifts the read).
    """

    def phi(y):
        return torch.stack([y, y**2], -1)

    def r(u):
        return u[..., 1]

    u = torch.tensor([[0.9, 1.0], [0.5, -0.2]], dtype=torch.float64)
    out = reset_gain(
        lambda x: x, r, phi, u, torch.zeros(2, dtype=torch.float64), 1, GRID
    )
    assert out["several_roots"].tolist() == [True, False]
    assert out["no_root"].tolist() == [False, True]
    assert torch.allclose(
        out["remainder"][0], torch.tensor([-0.1, 0.0], dtype=torch.float64), atol=1e-10
    )
    assert torch.allclose(
        out["remainder"][1], torch.tensor([0.5, -0.2], dtype=torch.float64), atol=1e-10
    )
    assert abs(out["read_shift"][0].item()) < 1e-10
    assert abs(out["read_shift"][1].item() - 0.2) < 1e-10
    assert abs(out["y_star"][0].item() - 1.0) < 1e-10
    assert abs(out["y_star"][1].item()) < 1e-10


def test_reset_gain_finds_a_close_pair_of_roots():
    """
    r(phi(y)) = (y - a)^2 with a off the grid and u_0 = phi(a + 1e-6): the two
    roots a +- 1e-6 lie in one grid cell without a sign change; the reference
    must still be phi(y_t) itself, so Z_0 = 0.
    """
    a = 0.3013

    def phi(y):
        return torch.stack([y, (y - a) ** 2], -1)

    def r(u):
        return u[..., 1]

    y_t = torch.tensor([a + 1e-6], dtype=torch.float64)
    u = phi(y_t)
    out = reset_gain(
        lambda x: x, r, phi, u, torch.zeros(1, dtype=torch.float64), 1, GRID
    )
    assert abs(out["y_star"][0].item() - y_t.item()) < 1e-12
    assert out["remainder"].abs().max().item() < 1e-12
    assert abs(out["z"].item()) < 1e-12
    assert bool(out["several_roots"][0]) and not bool(out["no_root"][0])


def test_novelty_on_line():
    states = torch.tensor([[i, 0] for i in range(10)], dtype=torch.float64)
    u = torch.tensor([[2.5, 0], [0, 3], [4, 0]], dtype=torch.float64)
    expected = torch.tensor([0.5, 3, 0], dtype=torch.float64)
    torch.testing.assert_close(novelty(u, states), expected, atol=1e-12, rtol=0)


def test_novelty_scale_invariance():
    g = torch.Generator().manual_seed(1)
    states = torch.randn(100, 16, generator=g, dtype=torch.float64)
    u = torch.randn(30, 16, generator=g, dtype=torch.float64)
    torch.testing.assert_close(
        novelty(7 * u, 7 * states), novelty(u, states), rtol=1e-12, atol=0
    )


def test_novelty_chunks_match_brute_force():
    g = torch.Generator().manual_seed(0)
    states = torch.randn(5000, 16, generator=g, dtype=torch.float64)
    u = torch.randn(300, 16, generator=g, dtype=torch.float64)
    distances = torch.cdist(torch.cat((states, u)), states)
    distances.fill_diagonal_(torch.inf)
    nearest = distances.amin(dim=1)
    expected = nearest[5000:] / nearest[:5000].median()
    torch.testing.assert_close(novelty(u, states), expected, rtol=1e-12, atol=0)
