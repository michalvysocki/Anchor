"""
Diagnostics of the rollout mechanism beyond the trained horizon (mechanism
hypothesis "rollout covariate shift", Obsidian research note). The memory
path m_k is validated in experiments/explore/memory_path (README there).
"""

import torch


def memory_path(
    f, r, u: torch.Tensor, c: torch.Tensor, c_next: torch.Tensor
) -> torch.Tensor:
    """
    Memory path m_k per window: the first-order effect of y_{t+k} on the
    prediction of y_{t+k+2} with the prediction of y_{t+k+1} held fixed,

        m_k = g^T P J_f(u) c,  g = grad (r o f)(f(u)),
        P = I - c_next grad r(f(u))^T / (grad r(f(u))^T c_next),

    with P the oblique projection onto the local kernel of the decoder
    along the code vector c_next.

    Args:
        f: dynamics, (B, D) -> (B, D).
        r: decoder, (B, D) -> (B,).
        u: rollout state u_k, (B, D).
        c: code vector c_k = d u_k / d y_{t+k} at fixed y_{t+k-1}, (B, D).
        c_next: code vector c_{k+1}, (B, D).

    Returns:
        m_k, (B,).
    """

    u_next, p = torch.func.jvp(f, (u,), (c,))
    _, dr_p = torch.func.jvp(r, (u_next,), (p,))
    _, dr_c_next = torch.func.jvp(r, (u_next,), (c_next,))

    alpha = (dr_p / dr_c_next)[:, None]
    p_proj = p - alpha * c_next

    _, m_k = torch.func.jvp(lambda x: r(f(x)), (u_next,), (p_proj,))

    return m_k


def reset_gain(f, r, phi, u, y, j, y_grid) -> dict:
    """
    Reset gain at step k per window (pilot experiments/explore/reset_gain,
    README "Measure"): the rollout from u_k against the rollout from the
    reference state phi(y*) on the encoder curve, read as u_k,
    r(phi(y*)) = r(u_k). With several solutions on the grid, the one with
    phi(y*) nearest to u_k; with none, the grid point with the nearest read
    (the reset then also shifts the current read).

        Z = MSE_reset - MSE_rollout = alignment + size,
        alignment = -2 E[Delta e_reset],  size = -E[Delta^2],

    with Delta = r(f^j(u_k)) - r(f^j(phi(y*))) and e_reset = r(f^j(phi(y*))) - y.

    Args:
        f: dynamics, (B, D) -> (B, D).
        r: decoder, (B, D) -> (B,).
        phi: encoder of one observation, (B,) -> (B, D).
        u: rollout state u_k, (B, D).
        y: observations y_{t+k+j}, (B,).
        j: steps after the reset, j >= 1.
        y_grid: sorted grid of candidate y*, (G,).

    Returns:
        dict with "z", "alignment", "size" (scalars); "contribution"
        (e_reset^2 - e_rollout^2), "read_shift" (r(phi(y*)) - r(u_k)),
        "several_roots", "no_root", "y_star" (B,); "remainder" u_k - phi(y*) (B, D).
    """

    v = r(u)
    g = r(phi(y_grid))
    d = g[None, :] - v[:, None]

    left = d[:, :-1]
    right = d[:, 1:]
    mask = (left == 0) | (left * right < 0)

    last_is_root = d[:, -1] == 0
    root_count = mask.sum(dim=1) + last_is_root.long()
    several_roots = root_count > 1
    no_root = root_count == 0
    b_idx, i_idx = mask.nonzero(as_tuple=True)
    lo = y_grid[i_idx]
    hi = y_grid[i_idx + 1]
    d_lo = left[b_idx, i_idx]
    hi = torch.where(d_lo == 0, lo, hi)

    for _ in range(55):
        mid = (lo + hi) / 2
        d_mid = r(phi(mid)) - v[b_idx]
        go_right = d_lo * d_mid > 0

        lo = torch.where(go_right, mid, lo)
        d_lo = torch.where(go_right, d_mid, d_lo)
        hi = torch.where(go_right, hi, mid)

    roots = (lo + hi) / 2
    candidates = roots.new_zeros(left.shape)
    candidates[b_idx, i_idx] = roots
    last_y = y_grid[-1].expand(u.shape[0], 1)
    candidates = torch.cat((candidates, last_y), dim=1)
    valid = torch.cat((mask, last_is_root[:, None]), dim=1)
    dist_sq = u.new_full(valid.shape, torch.inf)
    dist_sq[b_idx, i_idx] = (phi(roots) - u[b_idx]).square().sum(dim=-1)
    last_states = phi(last_y[last_is_root, 0])
    dist_sq[last_is_root, -1] = (last_states - u[last_is_root]).square().sum(dim=-1)
    dist_sq = dist_sq.masked_fill(~valid, torch.inf)
    best_idx = dist_sq.argmin(dim=1)
    best_root = candidates.gather(1, best_idx[:, None]).squeeze(1)
    fallback = y_grid[d.abs().argmin(dim=1)]
    y_star = torch.where(no_root, fallback, best_root)

    ref = phi(y_star)
    remainder = u - ref
    read_shift = r(ref) - v

    roll_state = u
    reset_state = ref
    for _ in range(j):
        roll_state = f(roll_state)
        reset_state = f(reset_state)

    roll = r(roll_state)
    reset = r(reset_state)
    delta = roll - reset
    e_reset = reset - y
    e_roll = roll - y

    contribution = e_reset.square() - e_roll.square()
    z = contribution.mean()
    alignment = -2 * (delta * e_reset).mean()
    size = -delta.square().mean()

    return {
        "z": z,
        "alignment": alignment,
        "size": size,
        "contribution": contribution,
        "remainder": remainder,
        "read_shift": read_shift,
        "several_roots": several_roots,
        "no_root": no_root,
        "y_star": y_star,
    }


@torch.no_grad()
def novelty(u: torch.Tensor, states: torch.Tensor) -> torch.Tensor:
    """
    Novelty ν_k per window (experiments/explore/reset_gain/README.md):
    Euclidean distance to the nearest neighbour in S, divided by the median
    distance from each point in S to its nearest other point in S.

    Args:
        u: query states u_k, (B, D).
        states: reference set S, (N, D), N >= 2.

    Returns:
        ν_k, (B,).
    """

    chunk_size = 2048
    nearest = []
    for start in range(0, len(states), chunk_size):
        distances = torch.cdist(states[start : start + chunk_size], states)
        distances.diagonal(offset=start).fill_(torch.inf)
        nearest.append(distances.amin(dim=1))
        del distances

    scale = torch.cat(nearest).median()
    queries = [torch.cdist(rows, states).amin(dim=1) for rows in u.split(chunk_size)]
    return torch.cat(queries) / scale
