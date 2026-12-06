from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
from pathlib import Path

import torch

from a2m.policy.history_mutation import (
    HistoryMutationConfig,
    HistoryTransformerMutation,
)

CHECKPOINT_FORMAT = "pom_origin_history_transformer_metagbt_v1"
OPERATOR_HEAD_STATE_KEYS = (
    "query_projection.weight",
    "query_projection.bias",
    "key_projection.weight",
    "key_projection.bias",
    "head_mix",
)


def local_tasks_per_function(global_count: int, *, rank: int, world_size: int) -> int:
    quotient, remainder = divmod(global_count, world_size)
    return quotient + int(rank < remainder)


def write_history(path: Path, rows: list[dict[str, float | int]]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def save_checkpoint(
    path: Path,
    *,
    model: HistoryTransformerMutation,
    optimizer: torch.optim.Optimizer,
    model_config: HistoryMutationConfig,
    args: argparse.Namespace,
    outer_epoch: int,
    global_update: int,
) -> None:
    payload = {
        "format": CHECKPOINT_FORMAT,
        "outer_epoch": outer_epoch,
        "global_update": global_update,
        "model_config": asdict(model_config),
        "training_config": vars(args),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)
