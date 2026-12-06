from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import torch

CONTINUOUS_MODE = "continuous"
MIXED_INTEGER_MODE = "mixed-integer"
VARIABLE_MODES = (CONTINUOUS_MODE, MIXED_INTEGER_MODE)
MIXED_VARIABLE_PROTOCOL_VERSION = "mv_round_before_evaluation_step1_v1"

MIXED_RATIO_BY_FUNCTION: dict[int, float] = {
    1: 0.70,
    2: 0.50,
    3: 0.40,
    4: 0.40,
    5: 0.70,
    6: 0.20,
    7: 0.60,
    8: 0.20,
    9: 0.15,
    10: 0.20,
    11: 0.40,
    12: 0.30,
    13: 0.60,
    14: 0.60,
    15: 0.20,
    16: 0.40,
    17: 0.40,
    18: 0.30,
    19: 0.20,
    20: 0.20,
    21: 0.15,
    22: 0.15,
    23: 0.40,
    24: 0.40,
}


def validate_variable_mode(mode: str) -> str:
    normalized = str(mode).strip().lower()
    if normalized not in VARIABLE_MODES:
        raise ValueError(f"variable mode must be one of {VARIABLE_MODES}, got {mode!r}")
    return normalized


def mixed_ratio(function_id: int) -> float:
    return MIXED_RATIO_BY_FUNCTION.get(int(function_id), 0.30)


def integer_indices(dim: int, function_id: int) -> tuple[int, ...]:

    if dim < 1:
        raise ValueError("dimension must be positive")
    if dim == 1:
        return ()
    count = int(round(mixed_ratio(function_id) * dim))
    count = max(1, min(dim - 1, count))
    stride = max(1, dim // count)
    selected = sorted({index * stride for index in range(count) if index * stride < dim})
    while len(selected) < count:
        for index in range(dim):
            if index not in selected:
                selected.append(index)
                if len(selected) == count:
                    break
    return tuple(sorted(selected[:count]))


def round_mixed_numpy(
    values: np.ndarray,
    *,
    function_id: int,
    step: float = 1.0,
) -> np.ndarray:

    if step <= 0.0 or not np.isfinite(step):
        raise ValueError("integer step must be finite and positive")
    rows = np.asarray(values)
    if rows.ndim not in (1, 2):
        raise ValueError(f"mixed-variable values must be 1D or 2D, got {rows.shape}")
    dim = int(rows.shape[-1])
    indices = integer_indices(dim, function_id)
    if not indices:
        return rows.copy()
    rounded = rows.copy()
    rounded[..., indices] = np.round(rounded[..., indices] / step) * step
    return rounded


def mixed_integer_mask_torch(
    function_ids: torch.Tensor,
    *,
    dim: int,
) -> torch.Tensor:
    if function_ids.ndim != 1:
        raise ValueError("function_ids must be one-dimensional")
    if dim < 1:
        raise ValueError("dimension must be positive")
    mask = torch.zeros(
        (function_ids.shape[0], dim),
        dtype=torch.bool,
        device=function_ids.device,
    )
    for function_id in torch.unique(function_ids).tolist():
        row_mask = function_ids == int(function_id)
        indices = integer_indices(dim, int(function_id))
        if indices:
            row_indices = torch.nonzero(row_mask, as_tuple=False).flatten()
            index_tensor = torch.as_tensor(indices, device=function_ids.device)
            mask[row_indices[:, None], index_tensor[None, :]] = True
    return mask


def round_mixed_torch(
    values: torch.Tensor,
    *,
    function_ids: torch.Tensor,
    step: float = 1.0,
    straight_through: bool = False,
) -> torch.Tensor:

    if values.ndim < 2:
        raise ValueError("mixed-variable tensor must include batch and dimension axes")
    if values.shape[0] != function_ids.shape[0]:
        raise ValueError("function_ids length must equal the tensor batch dimension")
    if step <= 0.0:
        raise ValueError("integer step must be positive")
    mask = mixed_integer_mask_torch(function_ids, dim=int(values.shape[-1]))
    while mask.ndim < values.ndim:
        mask = mask.unsqueeze(1)
    discretized = torch.round(values / step) * step
    rounded = torch.where(mask, discretized, values)
    if straight_through:
        return values + (rounded - values).detach()
    return rounded


class TorchProblem(Protocol):
    function_ids: torch.Tensor

    def repair(self, chromosomes: torch.Tensor) -> torch.Tensor: ...

    def calfitness(self, chromosomes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]: ...


@dataclass
class MixedIntegerTorchProblem:
    problem: TorchProblem
    step: float = 1.0

    def repair(self, chromosomes: torch.Tensor) -> torch.Tensor:
        return self.problem.repair(chromosomes)

    def calfitness(self, chromosomes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        repaired = self.problem.repair(chromosomes)
        phenotype = round_mixed_torch(
            repaired,
            function_ids=self.problem.function_ids,
            step=self.step,
            straight_through=True,
        )
        _, fitness = self.problem.calfitness(phenotype)
        return torch.cat((fitness, repaired), dim=-1), fitness


__all__ = [
    "CONTINUOUS_MODE",
    "MIXED_INTEGER_MODE",
    "MIXED_RATIO_BY_FUNCTION",
    "MIXED_VARIABLE_PROTOCOL_VERSION",
    "MixedIntegerTorchProblem",
    "VARIABLE_MODES",
    "integer_indices",
    "mixed_integer_mask_torch",
    "mixed_ratio",
    "round_mixed_numpy",
    "round_mixed_torch",
    "validate_variable_mode",
]
