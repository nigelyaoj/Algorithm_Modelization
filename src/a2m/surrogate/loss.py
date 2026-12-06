from __future__ import annotations

import torch
from torch import Tensor


def pairwise_ranking_loss(prediction: Tensor, target: Tensor) -> Tensor:
    predicted_difference = prediction[:, :, None] - prediction[:, None, :]
    target_difference = target[:, :, None] - target[:, None, :]
    valid = target_difference.abs() > 0.05
    if not bool(valid.any()):
        return prediction.new_zeros(())
    agreement = target_difference.sign() * predicted_difference
    return torch.nn.functional.softplus(-agreement[valid]).mean()


def elite_ranking_loss(prediction: Tensor, target: Tensor, k: int = 5) -> Tensor:
    resolved_k = min(int(k), target.shape[-1] - 1)
    if resolved_k < 1:
        return prediction.new_zeros(())
    order = torch.argsort(target.float(), dim=-1, stable=True)
    elite = torch.gather(prediction, dim=1, index=order[:, :resolved_k])
    other = torch.gather(prediction, dim=1, index=order[:, resolved_k:])
    return torch.nn.functional.softplus(elite[:, :, None] - other[:, None, :]).mean()
