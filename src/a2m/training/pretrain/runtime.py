from __future__ import annotations

import argparse
import contextlib
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.optim import AdamW

from a2m.policy.history_mutation import (
    HistoryTransformerMutation,
)

CHECKPOINT_FORMAT = "history_pom_three_teacher_r0_coordinate_set_learnedcr_v1"


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def amp_context(device: torch.device, amp_dtype: str) -> contextlib.AbstractContextManager:
    if device.type != "cuda" or amp_dtype == "none":
        return contextlib.nullcontext()
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16)


def learning_rate_scale(
    step: int,
    *,
    total_steps: int,
    warmup_steps: int,
    min_lr_ratio: float,
) -> float:
    if total_steps < 1:
        raise ValueError("total_steps must be positive")
    if warmup_steps < 0 or warmup_steps >= total_steps:
        raise ValueError("warmup_steps must be in [0, total_steps)")
    if not 0.0 <= min_lr_ratio <= 1.0:
        raise ValueError("min_lr_ratio must be in [0,1]")
    if step < warmup_steps:
        return float(step + 1) / float(max(warmup_steps, 1))
    progress = min(
        max((step - warmup_steps) / max(total_steps - warmup_steps - 1, 1), 0.0),
        1.0,
    )
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr_ratio + (1.0 - min_lr_ratio) * cosine


def reduce_metrics(
    sums: dict[str, float],
    batches: int,
    *,
    device: torch.device,
    distributed: bool,
) -> dict[str, float]:
    names = tuple(sorted(sums))
    values = torch.tensor(
        [*(sums[name] for name in names), float(batches)],
        dtype=torch.float64,
        device=device,
    )
    if distributed:
        dist.all_reduce(values)
    denominator = float(values[-1].item())
    return {name: float(values[index].item() / denominator) for index, name in enumerate(names)}


def save_checkpoint(
    path: Path,
    *,
    model: HistoryTransformerMutation,
    optimizer: AdamW,
    args: argparse.Namespace,
    global_step: int,
    phase_batch: int,
    train_manifest_sha256: str,
    val_manifest_sha256: str,
    completed_manifests: list[dict[str, str]],
) -> None:
    payload = {
        "format": CHECKPOINT_FORMAT,
        "model_config": model.config_dict(),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "global_step": int(global_step),
        "phase_batch": int(phase_batch),
        "train_manifest_sha256": train_manifest_sha256,
        "val_manifest_sha256": val_manifest_sha256,
        "completed_manifests": completed_manifests,
        "training_config": vars(args),
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)
