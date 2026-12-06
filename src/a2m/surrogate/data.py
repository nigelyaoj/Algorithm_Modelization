from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Literal

import numpy as np

from a2m.history.manifest import TrajectoryManifest
from a2m.history.trajectory import TrajectoryArrays, TrajectoryRun, load_trajectory

NormalizerMode = Literal["last_k", "growing"]


@dataclass(frozen=True)
class LoadedRun:
    metadata: TrajectoryRun
    arrays: TrajectoryArrays


@dataclass(frozen=True)
class GenerationBatch:
    x: np.ndarray
    z: np.ndarray
    y: np.ndarray
    mean: np.ndarray
    std: np.ndarray
    generation: np.ndarray
    function_id: np.ndarray
    dim: int


def select_runs(
    manifest: TrajectoryManifest,
    *,
    functions: Iterable[int],
    dimensions: Iterable[int],
    teachers: Iterable[str],
    runs_per_group: int,
    run_offset: int = 0,
    require_complete_teacher_grid: bool = True,
) -> tuple[TrajectoryRun, ...]:
    if runs_per_group < 1:
        raise ValueError("runs_per_group must be positive")
    if run_offset < 0:
        raise ValueError("run_offset must be non-negative")
    allowed_functions = {int(value) for value in functions}
    allowed_dimensions = {int(value) for value in dimensions}
    allowed_teachers = {str(value) for value in teachers}
    groups: dict[tuple[int, int, str], list[TrajectoryRun]] = {}
    for run in manifest.runs:
        if (
            run.function_id in allowed_functions
            and run.dim in allowed_dimensions
            and run.teacher in allowed_teachers
        ):
            groups.setdefault((run.dim, run.function_id, run.teacher), []).append(run)
    requested = {
        (dim, function_id, teacher)
        for dim in allowed_dimensions
        for function_id in allowed_functions
        for teacher in allowed_teachers
    }
    missing = sorted(requested.difference(groups))
    if require_complete_teacher_grid and missing:
        raise ValueError(f"manifest is missing requested groups: {missing}")
    expected = requested if require_complete_teacher_grid else set(groups)
    if not expected:
        raise ValueError("manifest contains no requested trajectory groups")
    covered_dimension_functions = {(dim, function_id) for dim, function_id, _ in expected}
    required_dimension_functions = {
        (dim, function_id) for dim in allowed_dimensions for function_id in allowed_functions
    }
    missing_dimension_functions = sorted(
        required_dimension_functions.difference(covered_dimension_functions)
    )
    if missing_dimension_functions:
        raise ValueError(
            "manifest is missing all requested teachers for dimension/function "
            f"groups: {missing_dimension_functions}"
        )
    selected: list[TrajectoryRun] = []
    for key in sorted(expected):
        candidates = sorted(
            groups[key],
            key=lambda run: (run.instance_id, run.repeat_id, run.path, run.storage_member),
        )
        required = run_offset + runs_per_group
        if len(candidates) < required:
            raise ValueError(
                f"group {key} has {len(candidates)} runs; requested slice [{run_offset}:{required}]"
            )
        selected.extend(candidates[run_offset:required])
    return tuple(selected)


def load_runs(runs: Iterable[TrajectoryRun]) -> tuple[LoadedRun, ...]:
    loaded: list[LoadedRun] = []
    for run in runs:
        if not Path(run.path).is_file():
            raise FileNotFoundError(f"missing trajectory container: {run.path}")
        loaded.append(LoadedRun(metadata=run, arrays=load_trajectory(run)))
    return tuple(loaded)


def split_runs_by_dimension(runs: Iterable[LoadedRun]) -> dict[int, tuple[LoadedRun, ...]]:
    groups: dict[int, list[LoadedRun]] = {}
    for run in runs:
        groups.setdefault(run.metadata.dim, []).append(run)
    return {dim: tuple(values) for dim, values in sorted(groups.items())}


def history_normalizer(
    y: np.ndarray,
    *,
    generation: int,
    mode: NormalizerMode,
    history_length: int,
    epsilon: float,
) -> tuple[float, float]:
    if generation < 1 or generation >= y.shape[0]:
        raise ValueError("generation must have at least one previous state")
    if mode == "last_k":
        start = max(0, generation - history_length)
    elif mode == "growing":
        start = 0
    else:
        raise ValueError(f"unknown normalizer mode: {mode}")
    history = y[start:generation].reshape(-1).astype(np.float64)
    mean = float(history.mean())
    std = float(history.std(ddof=1)) if history.size > 1 else 0.0
    return mean, max(std, epsilon)


def make_generation_batch(
    items: Iterable[tuple[LoadedRun, int]],
    *,
    mode: NormalizerMode,
    history_length: int,
    epsilon: float = 1.0e-8,
) -> GenerationBatch:
    resolved = tuple(items)
    if not resolved:
        raise ValueError("generation batch is empty")
    dimensions = {run.metadata.dim for run, _ in resolved}
    if len(dimensions) != 1:
        raise ValueError("a generation batch must have one common dimension")
    xs: list[np.ndarray] = []
    zs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    means: list[float] = []
    stds: list[float] = []
    generations: list[int] = []
    function_ids: list[int] = []
    for run, generation in resolved:
        mean, std = history_normalizer(
            run.arrays.y,
            generation=generation,
            mode=mode,
            history_length=history_length,
            epsilon=epsilon,
        )
        current_y = run.arrays.y[generation].astype(np.float32)
        xs.append(run.arrays.x[generation].astype(np.float32))
        ys.append(current_y)
        zs.append(((current_y.astype(np.float64) - mean) / std).astype(np.float32))
        means.append(mean)
        stds.append(std)
        generations.append(generation)
        function_ids.append(run.metadata.function_id)
    return GenerationBatch(
        x=np.stack(xs),
        z=np.stack(zs),
        y=np.stack(ys),
        mean=np.asarray(means, dtype=np.float64),
        std=np.asarray(stds, dtype=np.float64),
        generation=np.asarray(generations, dtype=np.int64),
        function_id=np.asarray(function_ids, dtype=np.int64),
        dim=next(iter(dimensions)),
    )


class RandomGenerationSampler:
    def __init__(
        self,
        runs: Iterable[LoadedRun],
        *,
        history_length: int,
        seed: int,
    ) -> None:
        self.by_dimension = split_runs_by_dimension(runs)
        if not self.by_dimension:
            raise ValueError("sampler received no runs")
        self.dimensions = tuple(sorted(self.by_dimension))
        self.history_length = int(history_length)
        self.rng = np.random.default_rng(seed)

    def sample(self, generation_batch_size: int) -> GenerationBatch:
        if generation_batch_size < 1:
            raise ValueError("generation_batch_size must be positive")
        dim = self.dimensions[int(self.rng.integers(0, len(self.dimensions)))]
        candidates = self.by_dimension[dim]
        items: list[tuple[LoadedRun, int]] = []
        for _ in range(generation_batch_size):
            run = candidates[int(self.rng.integers(0, len(candidates)))]
            low = self.history_length
            high = run.arrays.y.shape[0]
            generation = int(self.rng.integers(low, high))
            items.append((run, generation))
        return make_generation_batch(
            items,
            mode="last_k",
            history_length=self.history_length,
        )
