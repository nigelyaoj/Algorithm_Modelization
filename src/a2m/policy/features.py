from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F


def _standardize(values: Tensor, *, dim: int, epsilon: float = 1.0e-8) -> Tensor:
    mean = values.mean(dim=dim, keepdim=True)
    std = values.std(dim=dim, keepdim=True, unbiased=True).clamp_min(epsilon)
    return (values - mean) / std


def _rank_order_history(
    history_x: Tensor,
    history_y: Tensor,
) -> tuple[Tensor, Tensor]:
    indices = torch.argsort(history_y.float(), dim=-1, stable=True)
    sorted_y = torch.gather(history_y, dim=2, index=indices)
    sorted_x = torch.gather(
        history_x,
        dim=2,
        index=indices[..., None].expand_as(history_x),
    )
    return sorted_x, sorted_y


def _current_fitness_order_history(
    history_x: Tensor,
    history_y: Tensor,
) -> tuple[Tensor, Tensor]:

    current_order = torch.argsort(history_y[:, -1].float(), dim=-1, stable=True)
    history_order = current_order[:, None, :].expand_as(history_y)
    aligned_y = torch.gather(history_y, dim=2, index=history_order)
    aligned_x = torch.gather(
        history_x,
        dim=2,
        index=history_order[..., None].expand_as(history_x),
    )
    return aligned_x, aligned_y


def align_history_to_current_fitness(
    history_x: Tensor,
    history_y: Tensor,
) -> tuple[Tensor, Tensor]:

    if history_x.ndim != 4 or history_y.ndim != 3:
        raise ValueError("history_x/history_y must be [B,K,N,D] and [B,K,N]")
    if history_x.shape[:3] != history_y.shape:
        raise ValueError("history population axes must match")
    return _current_fitness_order_history(history_x, history_y)


def _pom_fitness_rank_features(values: Tensor) -> Tensor:

    values = torch.nan_to_num(values.float(), nan=0.0, posinf=1.0e30, neginf=-1.0e30)
    z_score = _standardize(values, dim=-1)
    rank_order = torch.argsort(values, dim=-1, stable=True)
    standardized_rank = _standardize(
        torch.arange(values.shape[-1], dtype=values.dtype, device=values.device),
        dim=0,
    )
    rank_by_row = torch.empty_like(values).scatter(
        dim=-1,
        index=rank_order,
        src=standardized_rank.expand_as(values),
    )
    return torch.stack((z_score, rank_by_row), dim=-1)


def _population_geometry_features(history_x: Tensor) -> Tensor:

    if history_x.ndim != 4:
        raise ValueError("history_x must have shape [B,K,N,D]")
    values = history_x.to(dtype=torch.float32)
    rms = values.square().mean(dim=(-2, -1), keepdim=True).sqrt().clamp_min(1.0e-8)
    normalized = values / rms
    dimension = normalized.shape[-1]
    gram = torch.matmul(normalized, normalized.transpose(-1, -2)) / float(dimension)
    squared_norm = gram.diagonal(dim1=-2, dim2=-1)
    squared_distance = (
        squared_norm.unsqueeze(-1) + squared_norm.unsqueeze(-2) - 2.0 * gram
    ).clamp_min(0.0)
    distance = squared_distance.sqrt()
    return torch.cat((gram, distance), dim=-1).to(dtype=history_x.dtype)


def _masked_population_coordinate_features(
    history_x: Tensor,
    *,
    true_dim: Tensor | None,
    feature_dim: int,
) -> Tensor:

    if history_x.ndim != 4:
        raise ValueError("history_x must have shape [B,K,N,D]")
    batch_size, history_length, population_size, stored_dim = history_x.shape
    if stored_dim > feature_dim:
        raise ValueError(
            f"stored coordinate dimension {stored_dim} exceeds feature_dim={feature_dim}"
        )
    if true_dim is None:
        resolved_dim = torch.full(
            (batch_size,),
            stored_dim,
            dtype=torch.long,
            device=history_x.device,
        )
    else:
        if true_dim.reshape(-1).numel() != batch_size:
            raise ValueError("true_dim must contain one value per batch row")
        resolved_dim = true_dim.to(
            device=history_x.device,
            dtype=torch.long,
        ).reshape(-1)
    if bool((resolved_dim < 1).any()) or bool((resolved_dim > stored_dim).any()):
        raise ValueError(f"true_dim values must be in [1, {stored_dim}]")

    stored_positions = torch.arange(stored_dim, device=history_x.device)[None]
    stored_mask = stored_positions < resolved_dim[:, None]
    values = history_x.float() * stored_mask[:, None, None, :]
    valid_count = (resolved_dim.to(dtype=values.dtype) * float(population_size)).reshape(
        batch_size, 1, 1, 1
    )
    rms = (values.square().sum(dim=(-2, -1), keepdim=True) / valid_count).sqrt().clamp_min(1.0e-8)
    normalized = values / rms
    padded = F.pad(normalized, (0, feature_dim - stored_dim))

    feature_positions = torch.arange(feature_dim, device=history_x.device)[None]
    feature_mask = feature_positions < resolved_dim[:, None]
    expanded_mask = feature_mask[:, None, None, :].expand(
        batch_size,
        history_length,
        population_size,
        feature_dim,
    )
    return torch.cat((padded, expanded_mask.to(dtype=padded.dtype)), dim=-1).to(
        dtype=history_x.dtype
    )


def _population_coordinate_set_tokens(
    history_x: Tensor,
    *,
    true_dim: Tensor | None,
    feature_clip: float,
) -> tuple[Tensor, Tensor]:

    if history_x.ndim != 4:
        raise ValueError("history_x must have shape [B,K,N,D]")
    batch_size, _, population_size, stored_dim = history_x.shape
    if true_dim is None:
        resolved_dim = torch.full(
            (batch_size,),
            stored_dim,
            dtype=torch.long,
            device=history_x.device,
        )
    else:
        if true_dim.reshape(-1).numel() != batch_size:
            raise ValueError("true_dim must contain one value per batch row")
        resolved_dim = true_dim.to(
            device=history_x.device,
            dtype=torch.long,
        ).reshape(-1)
    if bool((resolved_dim < 1).any()) or bool((resolved_dim > stored_dim).any()):
        raise ValueError(f"true_dim values must be in [1, {stored_dim}]")

    positions = torch.arange(stored_dim, device=history_x.device)[None]
    coordinate_mask = positions < resolved_dim[:, None]
    values = history_x.float() * coordinate_mask[:, None, None, :]
    denominator = (resolved_dim.to(dtype=values.dtype) * float(population_size)).reshape(
        batch_size, 1, 1, 1
    )
    rms = (values.square().sum(dim=(-2, -1), keepdim=True) / denominator).sqrt().clamp_min(1.0e-8)
    normalized = values / rms
    population_mean = normalized.mean(dim=2, keepdim=True)
    current_best = normalized[:, :, :1, :]
    tokens = torch.stack(
        (
            normalized,
            normalized - population_mean,
            normalized - current_best,
        ),
        dim=-1,
    ).clamp(min=-feature_clip, max=feature_clip)
    token_mask = coordinate_mask[:, None, None, :, None]
    return tokens.to(dtype=history_x.dtype), token_mask
