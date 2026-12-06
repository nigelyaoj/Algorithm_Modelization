from __future__ import annotations

import torch
from torch import Tensor


def gather_rows(values: Tensor, order: Tensor) -> Tensor:
    if values.ndim == 2:
        return torch.gather(values, 1, order)
    if values.ndim == 3:
        return torch.gather(values, 1, order[..., None].expand_as(values))
    raise ValueError(f"unsupported row tensor shape: {tuple(values.shape)}")


def compute_supervision_loss(
    *,
    prediction: dict[str, Tensor],
    batch: dict[str, Tensor],
    model_dim: int,
    mask_policy: str,
    candidate_loss_weight: float,
) -> tuple[Tensor, dict[str, Tensor]]:
    order = torch.argsort(batch["history_y"][:, -1].float(), dim=1, stable=True)
    teacher_delta = gather_rows(batch["teacher_delta"], order)
    crossover = gather_rows(batch["crossover_mask"], order)
    accepted = gather_rows(batch["selection_accepted"], order)
    repair = gather_rows(batch["bound_repair_mask"], order)
    label_kind = gather_rows(batch["label_kind"], order)
    valid = (
        torch.arange(model_dim, device=teacher_delta.device)[None, None, :]
        < batch["true_dim"][:, None, None]
    ).expand_as(teacher_delta)
    if mask_policy == "all":
        mask = valid.expand_as(teacher_delta)
    elif mask_policy == "accepted-crossover":
        mask = crossover & accepted[..., None] & valid
    else:
        mask = crossover & valid

    mask = mask & ~repair
    mask_count = mask.sum()
    if int(mask_count.item()) < 1:
        raise RuntimeError("supervision batch contains no active coordinates")
    predicted_delta = prediction["mutation_x"].float() - prediction["parent_x"].float()
    error = predicted_delta - teacher_delta.float()
    absolute = error.abs()
    squared = error.square()
    element_loss = torch.nn.functional.smooth_l1_loss(
        predicted_delta,
        teacher_delta.float(),
        beta=0.02,
        reduction="none",
    )
    row_counts = mask.sum(dim=-1)
    active_rows = row_counts > 0
    row_loss = (element_loss * mask).sum(dim=-1) / row_counts.clamp_min(1)
    operator_loss = row_loss[active_rows].mean()
    candidate_target_delta = teacher_delta.float() * crossover.float()
    predicted_candidate_delta = prediction["candidate_x"].float() - prediction["parent_x"].float()
    candidate_mask = valid & ~repair
    candidate_element_loss = torch.nn.functional.smooth_l1_loss(
        predicted_candidate_delta,
        candidate_target_delta,
        beta=0.02,
        reduction="none",
    )
    candidate_row_counts = candidate_mask.sum(dim=-1)
    candidate_active_rows = candidate_row_counts > 0
    candidate_row_loss = (candidate_element_loss * candidate_mask).sum(
        dim=-1
    ) / candidate_row_counts.clamp_min(1)
    candidate_loss = candidate_row_loss[candidate_active_rows].mean()
    loss = operator_loss + candidate_loss_weight * candidate_loss
    best_rows = label_kind == 1
    best_mask = mask & best_rows[..., None]
    nonbest_mask = mask & ~best_rows[..., None]

    def masked_mean(values: Tensor, active: Tensor) -> Tensor:
        return values[active].mean() if bool(active.any()) else values.new_zeros(())

    metrics = {
        "loss": loss.detach(),
        "operator_loss": operator_loss.detach(),
        "candidate_loss": candidate_loss.detach(),
        "mae": masked_mean(absolute, mask).detach(),
        "rmse": masked_mean(squared, mask).sqrt().detach(),
        "best_mae": masked_mean(absolute, best_mask).detach(),
        "nonbest_mae": masked_mean(absolute, nonbest_mask).detach(),
        "crossover_fraction": (crossover & valid).sum().float().div(valid.sum()).detach(),
        "accepted_fraction": accepted.float().mean().detach(),
        "repair_fraction": (repair & valid).sum().float().div(valid.sum()).detach(),
        "active_coordinates": mask_count.detach().float(),
        "active_rows": active_rows.sum().detach().float(),
    }
    return loss, metrics
