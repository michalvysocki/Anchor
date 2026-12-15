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

    raise NotImplementedError
