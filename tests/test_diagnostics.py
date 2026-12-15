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
