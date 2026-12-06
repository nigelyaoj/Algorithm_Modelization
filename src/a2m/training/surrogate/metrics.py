from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import torch
from torch import Tensor, nn

from a2m.surrogate.data import (
    LoadedRun,
    make_generation_batch,
    split_runs_by_dimension,
)

from .runtime import autocast_context


def rank_rows(values: Tensor) -> Tensor:
    order = torch.argsort(values.float(), dim=-1, stable=True)
    ranks = torch.empty_like(order)
    positions = torch.arange(values.shape[-1], device=values.device)[None]
    return ranks.scatter(dim=-1, index=order, src=positions.expand_as(order)).float()


def row_spearman(prediction: Tensor, target: Tensor) -> Tensor:
    prediction_rank = rank_rows(prediction)
    target_rank = rank_rows(target)
    prediction_rank = prediction_rank - prediction_rank.mean(dim=-1, keepdim=True)
    target_rank = target_rank - target_rank.mean(dim=-1, keepdim=True)
    denominator = (
        prediction_rank.square().sum(dim=-1).sqrt() * target_rank.square().sum(dim=-1).sqrt()
    ).clamp_min(1.0e-8)
    return (prediction_rank * target_rank).sum(dim=-1) / denominator


def row_topk_recall(prediction: Tensor, target: Tensor, k: int = 10) -> Tensor:
    resolved_k = min(k, prediction.shape[-1])
    predicted = torch.topk(prediction, k=resolved_k, largest=False).indices
    actual = torch.topk(target, k=resolved_k, largest=False).indices
    matches = (predicted[:, :, None] == actual[:, None, :]).any(dim=-1)
    return matches.float().mean(dim=-1)


@dataclass
class MetricAccumulator:
    count: int = 0
    pred_squared_error: float = 0.0
    baseline_squared_error: float = 0.0
    pred_absolute_error: float = 0.0
    baseline_absolute_error: float = 0.0
    spearman_sum: float = 0.0
    top5_sum: float = 0.0
    top10_sum: float = 0.0
    generation_count: int = 0

    def update(self, prediction: Tensor, target: Tensor) -> None:
        difference = prediction.float() - target.float()
        self.count += target.numel()
        self.pred_squared_error += float(difference.square().sum().item())
        self.baseline_squared_error += float(target.float().square().sum().item())
        self.pred_absolute_error += float(difference.abs().sum().item())
        self.baseline_absolute_error += float(target.float().abs().sum().item())
        spearman = row_spearman(prediction, target)
        top5 = row_topk_recall(prediction, target, k=5)
        top10 = row_topk_recall(prediction, target)
        self.spearman_sum += float(spearman.sum().item())
        self.top5_sum += float(top5.sum().item())
        self.top10_sum += float(top10.sum().item())
        self.generation_count += target.shape[0]

    def metrics(self) -> dict[str, float | int]:
        if self.count < 1 or self.generation_count < 1:
            raise ValueError("cannot summarize empty metrics")
        pred_rmse = math.sqrt(self.pred_squared_error / self.count)
        baseline_rmse = math.sqrt(self.baseline_squared_error / self.count)
        pred_mae = self.pred_absolute_error / self.count
        baseline_mae = self.baseline_absolute_error / self.count
        return {
            "points": self.count,
            "generations": self.generation_count,
            "rmse": pred_rmse,
            "history_mean_rmse": baseline_rmse,
            "rmse_skill_vs_history_mean": 1.0 - pred_rmse / max(baseline_rmse, 1.0e-12),
            "mae": pred_mae,
            "history_mean_mae": baseline_mae,
            "mae_skill_vs_history_mean": 1.0 - pred_mae / max(baseline_mae, 1.0e-12),
            "spearman": self.spearman_sum / self.generation_count,
            "top5_recall": self.top5_sum / self.generation_count,
            "random_top5_recall": 0.05,
            "top10_recall": self.top10_sum / self.generation_count,
            "random_top10_recall": 0.1,
        }


@torch.inference_mode()
def evaluate(
    model: nn.Module,
    runs: Iterable[LoadedRun],
    *,
    device: torch.device,
    amp_dtype: str,
    history_length: int,
    generation_stride: int,
    generation_batch_size: int,
) -> dict[str, object]:
    model.eval()
    overall = MetricAccumulator()
    by_dimension: dict[int, MetricAccumulator] = {}
    grouped = split_runs_by_dimension(runs)
    for dim, dimension_runs in grouped.items():
        accumulator = by_dimension.setdefault(dim, MetricAccumulator())
        items = [
            (run, generation)
            for run in dimension_runs
            for generation in range(
                history_length,
                run.arrays.y.shape[0],
                generation_stride,
            )
        ]
        for start in range(0, len(items), generation_batch_size):
            batch = make_generation_batch(
                items[start : start + generation_batch_size],
                mode="growing",
                history_length=history_length,
            )
            current_x = torch.from_numpy(batch.x).to(device=device)
            target = torch.from_numpy(batch.z).to(device=device)
            with autocast_context(device, amp_dtype):
                prediction = model(current_x)
            overall.update(prediction, target)
            accumulator.update(prediction, target)
    return {
        "overall": overall.metrics(),
        "by_dimension": {
            str(dim): accumulator.metrics() for dim, accumulator in sorted(by_dimension.items())
        },
        "normalizer": "all prior generations from the same held-out trajectory",
    }


def dimension_balanced_proxy_score(metrics: dict[str, object]) -> float:

    by_dimension = dict(metrics["by_dimension"])
    if not by_dimension:
        raise ValueError("checkpoint metrics contain no dimensions")
    scores: list[float] = []
    for dimension_metrics in by_dimension.values():
        resolved = dict(dimension_metrics)
        top5_gain = (float(resolved["top5_recall"]) - 0.05) / 0.95
        top10_gain = (float(resolved["top10_recall"]) - 0.10) / 0.90
        scores.append(0.50 * top5_gain + 0.25 * top10_gain + 0.25 * float(resolved["spearman"]))
    return float(np.mean(scores))
