import pytest
import torch

from anchor.diagnostics import memory_path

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
