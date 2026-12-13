"""Diversity regularizers and observation metrics for the GNN reranker.

Design principles
-----------------
1. Bounded: every function returns a scalar in [0, 1].
2. Top-K gated: only candidates softly inside the top-k participate.
   A plain softmax over N candidates lets long-tail items dilute the
   top-k signal.
3. Achievable target: never compare against 1/G when G > k. The
   reference distribution is always realizable by k items.
4. Row-normalized genre matrix: multi-genre items contribute unit
   total mass, not a mass proportional to their tag count.
"""

import math
from typing import Optional

import torch
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# Internal helpers
# --------------------------------------------------------------------------- #

def _row_normalize(M: torch.Tensor) -> torch.Tensor:
    return M / M.sum(dim=1, keepdim=True).clamp(min=1e-6)


def _topk_gate(scores: torch.Tensor, k: int, temperature: float) -> torch.Tensor:
    """Smooth indicator of ``s_i >= top_k_threshold``, values in (0, 1)."""
    k_eff = min(k, scores.numel())
    with torch.no_grad():
        threshold = scores.detach().topk(k_eff).values[-1]
    return torch.sigmoid((scores - threshold) / max(temperature, 1e-6))


def _topk_weights(scores: torch.Tensor, k: int, temperature: float) -> torch.Tensor:
    w = _topk_gate(scores, k, temperature)
    return w / w.sum().clamp(min=1e-6)


# --------------------------------------------------------------------------- #
# Regularizer (training loss, optional)
# --------------------------------------------------------------------------- #

def genre_concentration_reg(
    scores: torch.Tensor,
    genre_matrix: torch.Tensor,
    k: int = 10,
    temperature: float = 0.5,
) -> torch.Tensor:
    """Squared-L2 concentration of the soft top-k genre distribution.

    Returns a scalar in [0, 1]:
        * 0 → soft top-k spreads mass over min(k, #genres) distinct genres
        * 1 → soft top-k collapses onto a single genre

    The reference point ``1 / min(k, #present_genres)`` is always
    achievable, so the gradient does *not* push scores down unconditionally
    when G > k.
    """
    N, G = genre_matrix.shape
    if G <= 1 or N <= 1:
        return scores.new_zeros(())

    k_eff = min(k, N)
    M = _row_normalize(genre_matrix)
    w = _topk_weights(scores, k_eff, temperature)      # [N], sum=1
    g_bar = w @ M                                      # [G], sum=1
    conc = (g_bar ** 2).sum()                          # ∈ [1/k_eff, 1]

    conc_min = 1.0 / k_eff
    reg = (conc - conc_min) / max(1.0 - conc_min, 1e-6)
    return reg.clamp(min=0.0)


# --------------------------------------------------------------------------- #
# Observation metrics (logging only)
# --------------------------------------------------------------------------- #

def soft_genre_diversity(
    scores: torch.Tensor,
    genre_matrix: torch.Tensor,
    temperature: float = 0.5,
    k: Optional[int] = None,
) -> torch.Tensor:
    """Top-K soft genre entropy, normalized to [0, 1]."""
    N, G = genre_matrix.shape
    if G <= 1 or N <= 1:
        return scores.new_zeros(())

    k_eff = min(k if k is not None else N, N)
    M = _row_normalize(genre_matrix)
    w = _topk_weights(scores, k_eff, temperature)

    g_bar = w @ M
    g_bar = g_bar / g_bar.sum().clamp(min=1e-8)
    H = -(g_bar * (g_bar + 1e-8).log()).sum()

    present = int((genre_matrix.sum(dim=0) > 0).sum().item())
    max_genres = max(1, min(k_eff, present))
    return H / (math.log(max_genres) + 1e-8)


def soft_embedding_diversity(
    scores: torch.Tensor,
    embeddings: torch.Tensor,
    temperature: float = 0.5,
    k: Optional[int] = None,
) -> torch.Tensor:
    """Top-K expected pairwise cosine distance, normalized to [0, 1]."""
    N = scores.numel()
    if N <= 1:
        return scores.new_zeros(())

    k_eff = min(k if k is not None else N, N)
    embs = F.normalize(embeddings, dim=-1)
    w = _topk_weights(scores, k_eff, temperature)

    sim = embs @ embs.t()
    expected_sim = w @ sim @ w
    dist = 1.0 - expected_sim
    return (dist / 2.0).clamp(0.0, 1.0)


def topk_genre_coverage(
    scores: torch.Tensor,
    genre_matrix: torch.Tensor,
    k: int = 10,
    temperature: float = 0.5,
) -> torch.Tensor:
    """Differentiable expected distinct-genre coverage of the top-k, in [0,1]."""
    N, G = genre_matrix.shape
    if G <= 1 or N <= 1:
        return scores.new_zeros(())

    k_eff = min(k, N)
    with torch.no_grad():
        threshold = scores.detach().topk(k_eff).values[-1]
    shifted = (scores - threshold) / max(temperature, 1e-6)

    log_not_in_topk = F.logsigmoid(-shifted)                 # [N], ≤ 0
    mask = (genre_matrix > 0).to(scores.dtype)               # [N, G]
    log_not_covered = mask.t() @ log_not_in_topk             # [G], ≤ 0
    coverage = 1.0 - torch.exp(log_not_covered)              # [G], ∈ [0,1]

    present = genre_matrix.sum(dim=0) > 0
    if present.sum() == 0:
        return scores.new_zeros(())
    return coverage[present].mean()