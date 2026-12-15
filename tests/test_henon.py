import pytest
import torch

from anchor.envs.henon import attractor_points, state_jacobian


@pytest.mark.parametrize("k", [0, 1, 3, 6])
def test_state_jacobian(k):
    x = torch.from_numpy(attractor_points("insufficient", 16 + k)[:, 0])
    windows = x.unfold(0, k + 2, 1)
    initial = windows[:, :2].flip(1)
    jac = state_jacobian(windows[:, 1 : k + 1])

    def evolve(state):
        current, previous = state.unbind(1)
        for _ in range(k):
            current, previous = 1 - 1.4 * current**2 + 0.3 * previous, current
        return torch.stack((current, previous), dim=1)

    eps = 1e-6
    columns = [
        (evolve(initial + dx) - evolve(initial - dx)) / (2 * eps)
        for dx in eps * torch.eye(2, dtype=torch.float64)
    ]
    torch.testing.assert_close(jac, torch.stack(columns, dim=2), rtol=1e-6, atol=0)
    det = torch.linalg.det(jac)
    torch.testing.assert_close(
        det, torch.full_like(det, (-0.3) ** k), rtol=1e-10, atol=0
    )
