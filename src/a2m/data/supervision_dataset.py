from __future__ import annotations

import bisect
import io
import tarfile
from collections import OrderedDict, defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Sampler

from a2m.history.manifest import TrajectoryManifest
from a2m.history.trajectory import TrajectoryRun


@dataclass(frozen=True)
class SupervisionWindowLocation:
    run_index: int
    start_generation: int
    transition_index: int


@dataclass(frozen=True)
class SupervisionArrays:
    populations: np.ndarray
    fitnesses: np.ndarray
    teacher_delta: np.ndarray
    crossover_mask: np.ndarray
    bound_repair_mask: np.ndarray
    candidate_fitness: np.ndarray
    selection_accepted: np.ndarray
    label_kind: np.ndarray


def load_supervision_arrays(
    run: TrajectoryRun,
    *,
    archive: tarfile.TarFile,
) -> SupervisionArrays:
    extracted = archive.extractfile(run.storage_member)
    if extracted is None:
        raise FileNotFoundError(f"missing member {run.storage_member!r} in {run.path}")
    with np.load(io.BytesIO(extracted.read()), allow_pickle=False) as raw:
        required = {
            "populations_diff",
            "fitnesses",
            "teacher_delta",
            "crossover_mask",
            "bound_repair_mask",
            "candidate_fitness",
            "selection_accepted",
            "label_kind",
        }
        missing = required.difference(raw.files)
        if missing:
            raise ValueError(f"{run.path}::{run.storage_member} missing {sorted(missing)}")
        stored = np.asarray(raw["populations_diff"], dtype=np.float32)
        populations = np.cumsum(stored, axis=0, dtype=np.float32)
        populations = np.clip(populations, -1.0, 1.0)
        arrays = SupervisionArrays(
            populations=populations,
            fitnesses=np.asarray(raw["fitnesses"], dtype=np.float32),
            teacher_delta=np.asarray(raw["teacher_delta"], dtype=np.float32),
            crossover_mask=np.asarray(raw["crossover_mask"], dtype=np.bool_),
            bound_repair_mask=np.asarray(raw["bound_repair_mask"], dtype=np.bool_),
            candidate_fitness=np.asarray(raw["candidate_fitness"], dtype=np.float32),
            selection_accepted=np.asarray(raw["selection_accepted"], dtype=np.bool_),
            label_kind=np.asarray(raw["label_kind"], dtype=np.uint8),
        )
    expected_state = (run.time_steps, run.population_size, run.dim)
    expected_row = (run.generations, run.population_size)
    expected_coordinate = (*expected_row, run.dim)
    if arrays.populations.shape != expected_state:
        raise ValueError(f"population shape={arrays.populations.shape}, expected={expected_state}")
    if arrays.fitnesses.shape != expected_state[:2]:
        raise ValueError("fitness shape does not match trajectory metadata")
    for name in ("teacher_delta", "crossover_mask", "bound_repair_mask"):
        if getattr(arrays, name).shape != expected_coordinate:
            raise ValueError(f"{name} shape does not match trajectory metadata")
    for name in ("candidate_fitness", "selection_accepted", "label_kind"):
        if getattr(arrays, name).shape != expected_row:
            raise ValueError(f"{name} shape does not match trajectory metadata")
    for name in ("populations", "fitnesses", "teacher_delta", "candidate_fitness"):
        if not np.isfinite(getattr(arrays, name)).all():
            raise FloatingPointError(f"{run.path}::{run.storage_member} {name} is non-finite")
    return arrays


class GTDESupervisionWindowDataset:
    def __init__(
        self,
        manifest: TrajectoryManifest,
        *,
        cache_problems: int = 2,
    ) -> None:
        manifest.validate()
        if cache_problems < 1:
            raise ValueError("cache_problems must be positive")
        self.manifest = manifest
        self.cache_problems = int(cache_problems)
        self._starts = [0]
        for run in manifest.runs:
            self._starts.append(self._starts[-1] + run.window_count(manifest.history_length))
        self._problem_cache: OrderedDict[str, dict[str, SupervisionArrays]] = OrderedDict()
        runs_by_path: dict[str, list[TrajectoryRun]] = defaultdict(list)
        for run in manifest.runs:
            runs_by_path[run.path].append(run)
        self._runs_by_path = {path: tuple(runs) for path, runs in runs_by_path.items()}

    def __len__(self) -> int:
        return self._starts[-1]

    @property
    def num_runs(self) -> int:
        return len(self.manifest.runs)

    def run_index_span(self, run_index: int) -> range:
        return range(self._starts[run_index], self._starts[run_index + 1])

    def locate(self, index: int) -> SupervisionWindowLocation:
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        run_index = bisect.bisect_right(self._starts, index) - 1
        start = index - self._starts[run_index]
        return SupervisionWindowLocation(
            run_index=run_index,
            start_generation=start,
            transition_index=start + self.manifest.history_length - 1,
        )

    def __getitem__(self, index: int) -> dict[str, np.ndarray | np.integer]:
        location = self.locate(int(index))
        run = self.manifest.runs[location.run_index]
        arrays = self._load(run)
        start = location.start_generation
        end = start + self.manifest.history_length
        transition = location.transition_index
        return {
            "history_x": arrays.populations[start:end].copy(),
            "history_y": arrays.fitnesses[start:end].copy(),
            "teacher_delta": arrays.teacher_delta[transition].copy(),
            "crossover_mask": arrays.crossover_mask[transition].copy(),
            "bound_repair_mask": arrays.bound_repair_mask[transition].copy(),
            "candidate_fitness": arrays.candidate_fitness[transition].copy(),
            "selection_accepted": arrays.selection_accepted[transition].copy(),
            "label_kind": arrays.label_kind[transition].copy(),
            "true_dim": np.int64(run.dim),
            "function_id": np.int64(run.function_id),
            "instance_id": np.int64(run.instance_id),
            "repeat_id": np.int64(run.repeat_id),
            "start_generation": np.int64(start),
            "run_index": np.int64(location.run_index),
        }

    def _load(self, run: TrajectoryRun) -> SupervisionArrays:
        problem = self._problem_cache.get(run.path)
        if problem is None:
            path = Path(run.path)
            problem = {}
            with tarfile.open(path, mode="r") as archive:
                members = {item.storage_member: item for item in self._runs_by_path[run.path]}
                for member, member_run in members.items():
                    problem[member] = load_supervision_arrays(
                        member_run,
                        archive=archive,
                    )
            self._problem_cache[run.path] = problem
            while len(self._problem_cache) > self.cache_problems:
                self._problem_cache.popitem(last=False)
        else:
            self._problem_cache.move_to_end(run.path)
        return problem[run.storage_member]


class ProblemBlockBatchSampler(Sampler[list[int]]):
    def __init__(
        self,
        dataset: GTDESupervisionWindowDataset,
        *,
        batch_size: int,
        seed: int,
        rank: int,
        world_size: int,
        shuffle: bool,
        balance_dimensions: bool = False,
        expected_repeats: tuple[int, ...] = tuple(range(10)),
    ) -> None:
        if batch_size < 1 or world_size < 1 or not 0 <= rank < world_size:
            raise ValueError("invalid batch or distributed configuration")
        if not expected_repeats or len(set(expected_repeats)) != len(expected_repeats):
            raise ValueError("expected_repeats must be a non-empty unique tuple")
        groups: dict[tuple[int, int, int], list[int]] = defaultdict(list)
        for index, run in enumerate(dataset.manifest.runs):
            groups[(run.dim, run.function_id, run.instance_id)].append(index)
        expected_repeat_set = set(expected_repeats)
        malformed = [
            key
            for key, values in groups.items()
            if {dataset.manifest.runs[index].repeat_id for index in values} != expected_repeat_set
        ]
        if malformed:
            raise ValueError(
                f"problem {malformed[0]} does not contain repeats {sorted(expected_repeat_set)}"
            )
        if len(groups) % world_size:
            raise ValueError("problem count must be divisible by world size")
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.shuffle = bool(shuffle)
        self.balance_dimensions = bool(balance_dimensions)
        grouped_problem_runs = {
            key: tuple(
                sorted(
                    values,
                    key=lambda item: dataset.manifest.runs[item].repeat_id,
                )
            )
            for key, values in sorted(groups.items())
        }
        self.problem_runs_by_dimension: dict[int, tuple[tuple[int, ...], ...]] = {}
        for key, run_indices in grouped_problem_runs.items():
            self.problem_runs_by_dimension.setdefault(key[0], ())
            self.problem_runs_by_dimension[key[0]] += (run_indices,)
        self.problem_runs = tuple(grouped_problem_runs.values())
        self.rank_problem_count = len(self.problem_runs) // world_size
        if self.balance_dimensions:
            nondivisible = {
                dim: len(values)
                for dim, values in self.problem_runs_by_dimension.items()
                if len(values) % world_size
            }
            if nondivisible:
                raise ValueError(
                    f"dimension problem counts must be divisible by world_size: {nondivisible}"
                )
        windows_per_problem = {
            sum(len(dataset.run_index_span(run_index)) for run_index in run_indices)
            for run_indices in self.problem_runs
        }
        if len(windows_per_problem) != 1:
            raise ValueError("all problems must expose the same number of windows")
        self.windows_per_problem = windows_per_problem.pop()
        self.rank_window_count = self.rank_problem_count * self.windows_per_problem
        self.start_batch = 0
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def set_start_batch(self, start_batch: int) -> None:
        if start_batch < 0 or start_batch > len(self):
            raise ValueError(f"invalid start_batch={start_batch} for {len(self)} batches")
        self.start_batch = int(start_batch)

    def __len__(self) -> int:
        return int(np.ceil(self.rank_window_count / self.batch_size))

    def __iter__(self) -> Iterator[list[int]]:
        rng = np.random.default_rng(self.seed + self.epoch * 1_000_003)
        if self.balance_dimensions:
            assigned_by_dimension: dict[int, list[tuple[int, ...]]] = {}
            for dim, problem_runs in sorted(self.problem_runs_by_dimension.items()):
                order = np.arange(len(problem_runs), dtype=np.int64)
                if self.shuffle:
                    rng.shuffle(order)
                assigned_by_dimension[dim] = [
                    problem_runs[int(index)] for index in order[self.rank :: self.world_size]
                ]
            rank_problem_runs: list[tuple[int, ...]] = []
            depth = max(len(values) for values in assigned_by_dimension.values())
            for index in range(depth):
                for dim in sorted(assigned_by_dimension):
                    values = assigned_by_dimension[dim]
                    if index < len(values):
                        rank_problem_runs.append(values[index])
        else:
            order = np.arange(len(self.problem_runs), dtype=np.int64)
            if self.shuffle:
                rng.shuffle(order)
            rank_problem_runs = [
                self.problem_runs[int(index)] for index in order[self.rank :: self.world_size]
            ]
        pending: list[int] = []
        emitted_batches = 0
        for run_indices in rank_problem_runs:
            for run_index in run_indices:
                indices = np.fromiter(self.dataset.run_index_span(run_index), dtype=np.int64)
                if self.shuffle:
                    rng.shuffle(indices)
                pending.extend(int(value) for value in indices)
                while len(pending) >= self.batch_size:
                    if emitted_batches >= self.start_batch:
                        yield pending[: self.batch_size]
                    emitted_batches += 1
                    del pending[: self.batch_size]
        if pending:
            if emitted_batches >= self.start_batch:
                yield pending


def collate_supervision_windows(
    samples: Sequence[dict[str, np.ndarray | np.integer]],
    *,
    model_dim: int,
) -> dict[str, torch.Tensor]:
    if not samples:
        raise ValueError("cannot collate an empty batch")
    history_length, population_size, _ = np.asarray(samples[0]["history_x"]).shape
    batch_size = len(samples)
    history_x = torch.zeros(
        (batch_size, history_length, population_size, model_dim), dtype=torch.float32
    )
    history_y = torch.empty((batch_size, history_length, population_size), dtype=torch.float32)
    teacher_delta = torch.zeros((batch_size, population_size, model_dim), dtype=torch.float32)
    coordinate_fields = {
        name: torch.zeros((batch_size, population_size, model_dim), dtype=torch.bool)
        for name in ("crossover_mask", "bound_repair_mask")
    }
    row_fields = {
        "candidate_fitness": torch.empty((batch_size, population_size)),
        "selection_accepted": torch.empty((batch_size, population_size), dtype=torch.bool),
        "label_kind": torch.empty((batch_size, population_size), dtype=torch.uint8),
    }
    scalar_names = (
        "true_dim",
        "function_id",
        "instance_id",
        "repeat_id",
        "start_generation",
        "run_index",
    )
    scalars = {name: torch.empty((batch_size,), dtype=torch.long) for name in scalar_names}
    for row, sample in enumerate(samples):
        true_dim = int(sample["true_dim"])
        if true_dim > model_dim:
            raise ValueError(f"true_dim={true_dim} exceeds model_dim={model_dim}")
        history_x[row, :, :, :true_dim] = torch.from_numpy(
            np.asarray(sample["history_x"], dtype=np.float32)
        )
        history_y[row] = torch.from_numpy(np.asarray(sample["history_y"], dtype=np.float32))
        teacher_delta[row, :, :true_dim] = torch.from_numpy(
            np.asarray(sample["teacher_delta"], dtype=np.float32)
        )
        for name, output in coordinate_fields.items():
            output[row, :, :true_dim] = torch.from_numpy(np.asarray(sample[name], dtype=np.bool_))
        for name, output in row_fields.items():
            output[row] = torch.from_numpy(np.asarray(sample[name]))
        for name, output in scalars.items():
            output[row] = int(sample[name])
    return {
        "history_x": history_x,
        "history_y": history_y,
        "teacher_delta": teacher_delta,
        **coordinate_fields,
        **row_fields,
        **scalars,
    }


__all__ = [
    "GTDESupervisionWindowDataset",
    "ProblemBlockBatchSampler",
    "SupervisionArrays",
    "collate_supervision_windows",
    "load_supervision_arrays",
]
