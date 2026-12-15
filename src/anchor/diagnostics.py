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
