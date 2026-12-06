from __future__ import annotations

from typing import Any, Callable

import numpy as np
import torch

from .bbob import DIMENSIONS
from .bbob import make_objective as make_bbob_objective
from .mixed_variable import integer_indices, mixed_ratio


def make_objective(
    function_id: int,
    dimension: int,
    device: str | torch.device,
) -> tuple[Callable[[np.ndarray], np.ndarray], dict[str, Any]]:

    base_objective, base_metadata = make_bbob_objective(function_id, dimension, device)
    indices = integer_indices(dimension, function_id)
    base_torch_objective = getattr(base_objective, "torch_objective")

    def torch_objective(points: torch.Tensor) -> torch.Tensor:
        mixed = points.clone()
        mixed[..., list(indices)] = torch.clamp(torch.round(mixed[..., list(indices)]), -10.0, 10.0)
        return base_torch_objective(mixed)

    def objective(rows: np.ndarray) -> np.ndarray:
        points = np.asarray(rows, dtype=np.float64).copy()
        points[:, indices] = np.clip(np.rint(points[:, indices]), -10.0, 10.0)
        return base_objective(points)

    objective.torch_objective = torch_objective

    metadata = {
        **base_metadata,
        "implementation": "POM BBOB_pkg/BBOB + DEMV mixed-variable wrapper",
        "base_implementation": base_metadata["implementation"],
        "integer_indices": indices,
        "integer_ratio": mixed_ratio(function_id),
        "integer_step": 1.0,
        "integer_rounding": "round-to-even",
        "continuous_fopt": 0.0,
    }
    return objective, metadata


__all__ = ["DIMENSIONS", "make_objective"]
