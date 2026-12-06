from __future__ import annotations

import torch


def signed_log_fitness(
    y: torch.Tensor,
    *,
    log_scale: float,
    clip: float,
) -> torch.Tensor:
    values = torch.nan_to_num(y.float(), nan=0.0, posinf=1.0e30, neginf=-1.0e30)
    transformed = torch.sign(values) * torch.log1p(values.abs()) / float(log_scale)
    return transformed.clamp(-float(clip), float(clip))


def inverse_signed_log_fitness(
    transformed: torch.Tensor,
    *,
    log_scale: float,
    clip: float,
) -> torch.Tensor:
    values = transformed.float().clamp(-float(clip), float(clip))
    magnitude = torch.expm1(values.abs() * float(log_scale))
    return torch.sign(values) * magnitude


def population_fitness_features(
    y: torch.Tensor,
    *,
    clip: float,
) -> torch.Tensor:

    if y.ndim < 2:
        raise ValueError(f"fitness tensor must have a population axis, got shape={y.shape}")
    values = torch.nan_to_num(y.float(), nan=0.0, posinf=1.0e30, neginf=-1.0e30)

    statistic_values = values.double()
    mean = statistic_values.mean(dim=-1, keepdim=True)
    std = statistic_values.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1.0e-12)
    z_score = ((statistic_values - mean) / std).clamp(-float(clip), float(clip))
    z_score = torch.nan_to_num(
        z_score,
        nan=0.0,
        posinf=float(clip),
        neginf=-float(clip),
    ).to(dtype=values.dtype)

    better = values.unsqueeze(-2) < values.unsqueeze(-1)
    rank_norm = better.sum(dim=-1).to(dtype=values.dtype) / max(1, y.shape[-1] - 1)
    return torch.stack([rank_norm, z_score], dim=-1)
