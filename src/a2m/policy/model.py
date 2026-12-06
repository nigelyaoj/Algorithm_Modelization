from __future__ import annotations

import math
from typing import Literal

import torch
from torch import Tensor

CrossoverOrder = Literal["official_release", "paper"]


def one_to_one_greedy_selection(
    parent_x: Tensor,
    parent_y: Tensor,
    candidate_x: Tensor,
    candidate_y: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:

    if parent_x.shape != candidate_x.shape:
        raise ValueError("parent and candidate populations must share [B,N,D]")
    if parent_y.shape != candidate_y.shape or parent_x.shape[:2] != parent_y.shape:
        raise ValueError("parent/candidate fitness must share [B,N]")
    accepted = candidate_y < parent_y
    next_x = torch.where(accepted[..., None], candidate_x, parent_x)
    next_y = torch.where(accepted, candidate_y, parent_y)
    return next_x, next_y, accepted


def pom_metagbt_loss(
    *,
    parent_y: Tensor,
    selected_x: Tensor,
    selected_y: Tensor,
    diversity_weight: float = 0.005,
    denominator_floor: float = 1.0e-8,
) -> tuple[Tensor, dict[str, Tensor]]:

    if parent_y.ndim != 2 or selected_y.shape != parent_y.shape:
        raise ValueError("parent_y and selected_y must share [B,N]")
    if selected_x.shape[:2] != parent_y.shape:
        raise ValueError("selected_x must have shape [B,N,D]")
    if diversity_weight < 0.0 or not math.isfinite(diversity_weight):
        raise ValueError("diversity_weight must be finite and non-negative")
    if denominator_floor <= 0.0:
        raise ValueError("denominator_floor must be positive")
    denominator = parent_y.mean(dim=-1).abs().clamp_min(denominator_floor)
    normalized_change = (selected_y.mean(dim=-1) - parent_y.mean(dim=-1)) / denominator
    diversity = selected_x.std(dim=-2, unbiased=True).mean(dim=-1)
    per_state_loss = normalized_change - float(diversity_weight) * diversity.to(
        normalized_change.dtype
    )
    if not torch.isfinite(per_state_loss).all():
        raise FloatingPointError("POM MetaGBT loss contains non-finite values")
    return per_state_loss, {
        "normalized_fitness_improvement": -normalized_change.detach(),
        "population_diversity": diversity.detach(),
        "pom_objective": -per_state_loss.detach(),
    }
