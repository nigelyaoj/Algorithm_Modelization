from __future__ import annotations

import importlib.resources as resources
import io
import pickle
from functools import lru_cache
from typing import Any, Callable

import numpy as np
import torch

from . import bbobfunctions
from .utils import getFitness, setOffset

DIMENSIONS = frozenset({20, 50, 100, 200, 500})
DATA_PACKAGE = "a2m.evaluation.benchmarks.data.bbob"
F21_MEMORY_SAFE_DIMENSIONS = frozenset({500})
F21_EVALUATION_CHUNK_SIZE = 8


def _load_pickle_on_cpu(path: Any) -> dict[int, dict[str, Any]]:

    original = torch.storage._load_from_bytes
    torch.storage._load_from_bytes = lambda data: torch.load(
        io.BytesIO(data), map_location="cpu", weights_only=False
    )
    try:
        with path.open("rb") as handle:
            payload = pickle.load(handle)
    finally:
        torch.storage._load_from_bytes = original
    if not isinstance(payload, dict) or sorted(payload) != list(range(1, 25)):
        raise ValueError(f"Invalid BBOB offset map: {path}")
    return payload


@lru_cache(maxsize=None)
def load_offsets(dimension: int) -> dict[int, dict[str, Any]]:
    if dimension not in DIMENSIONS:
        raise ValueError(f"BBOB does not support D{dimension}; dimensions={sorted(DIMENSIONS)}")
    path = resources.files(DATA_PACKAGE).joinpath(f"bbobOffsets_dim{dimension}.pkl")
    return _load_pickle_on_cpu(path)


def _to_device(value: Any, device: torch.device) -> Any:
    if torch.is_tensor(value):
        return value.to(device=device)
    if isinstance(value, dict):
        return {key: _to_device(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [_to_device(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(_to_device(item, device) for item in value)
    return value


def _evaluation_chunk_size(function_id: int, dimension: int, population_rows: int) -> int | None:
    if (
        function_id == 21
        and dimension in F21_MEMORY_SAFE_DIMENSIONS
        and population_rows > F21_EVALUATION_CHUNK_SIZE
    ):
        return F21_EVALUATION_CHUNK_SIZE
    return None


def _evaluate_in_chunks(
    points: torch.Tensor,
    evaluator: Callable[[torch.Tensor], torch.Tensor],
    chunk_size: int | None,
) -> torch.Tensor:
    if chunk_size is None or len(points) <= chunk_size:
        return evaluator(points)
    return torch.cat(
        [
            evaluator(points[start : start + chunk_size])
            for start in range(0, len(points), chunk_size)
        ],
        dim=0,
    )


def make_objective(
    function_id: int,
    dimension: int,
    device: str | torch.device,
) -> tuple[Callable[[np.ndarray], np.ndarray], dict[str, Any]]:
    if function_id not in range(1, 25):
        raise ValueError(f"BBOB defines F1-F24; got F{function_id}")
    evaluation_device = torch.device(device)
    if evaluation_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"BBOB requested unavailable device: {evaluation_device}")
    bbobfunctions.configure_device(evaluation_device)

    function = dict(bbobfunctions.FUNCTIONS[function_id])
    function["xlb"] = -10.0
    function["xub"] = 10.0
    offset = _to_device(load_offsets(dimension)[function_id], evaluation_device)
    setOffset(function, offset)

    def torch_objective(points: torch.Tensor) -> torch.Tensor:

        if points.ndim != 2 or points.shape[-1] != dimension:
            raise ValueError(
                f"BBOB F{function_id} expects (*, {dimension}); got {tuple(points.shape)}"
            )
        if points.device != evaluation_device:
            raise ValueError(
                f"BBOB differentiable evaluation requires {evaluation_device}; got {points.device}"
            )
        clipped = points.clamp(-10.0, 10.0).to(dtype=torch.float32)
        bbobfunctions.configure_device(evaluation_device)
        values = _evaluate_in_chunks(
            clipped,
            lambda chunk: getFitness(chunk, function),
            _evaluation_chunk_size(function_id, dimension, len(clipped)),
        )

        return values.to(dtype=points.dtype)

    def objective(rows: np.ndarray) -> np.ndarray:

        points = torch.as_tensor(
            np.asarray(rows, dtype=np.float64),
            dtype=torch.float64,
            device=evaluation_device,
        )
        with torch.inference_mode():
            values = torch_objective(points)
        return values.detach().cpu().numpy().astype(np.float64, copy=False)

    objective.torch_objective = torch_objective

    metadata = {
        "implementation": "POM BBOB_pkg/BBOB",
        "dtype": "torch.float32",
        "bounds": [-10.0, 10.0],
        "evaluation_device": str(evaluation_device),
        "f20_stochastic_per_evaluation": function_id == 20,
    }
    return objective, metadata
