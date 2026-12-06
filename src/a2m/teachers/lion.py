from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol, Sequence

import numpy as np

from a2m.data.gtde import normalize_population
from a2m.data.gtde_supervision import (
    LABEL_BEST_AGGREGATE,
    LABEL_NONBEST,
    GTDESupervisionTrajectory,
)
from a2m.problems.problems import POMTFProblem


class PopulationHistoryOptimizer(Protocol):
    fes: int

    def optimize(
        self,
        func: object,
        *,
        verbose: bool = False,
        store_history: bool = True,
    ) -> tuple[list[tuple[np.ndarray, np.ndarray]], np.ndarray, np.ndarray]: ...


@dataclass(frozen=True)
class ProjectedLionConfig:
    population_size: int = 100
    max_fes: int = 10_000
    learning_rate: float = 0.01
    beta1: float = 0.90
    beta2: float = 0.99
    minimum_learning_rate_ratio: float = 0.05
    gradient_clip: float = 100.0


def pom_tf_gradient(problem: POMTFProblem, rows: np.ndarray) -> np.ndarray:

    x = np.asarray(rows, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != problem.record.dim:
        raise ValueError(f"invalid gradient input shape={x.shape}")
    z = x - problem.record.omega_array[None, :]
    function_id = problem.record.function_id
    if function_id == 1:
        gradient = np.sign(z)
    elif function_id == 2:
        gradient = np.sign(z)
        pair_sign = np.sign(z[:, :-1] + z[:, 1:])
        gradient[:, :-1] += pair_sign
        gradient[:, 1:] += pair_sign
    elif function_id == 3:
        gradient = 2.0 * z
    elif function_id == 4:
        gradient = np.zeros_like(z)
        max_indices = np.argmax(np.abs(z), axis=1)
        row_indices = np.arange(z.shape[0])
        gradient[row_indices, max_indices] = np.sign(z[row_indices, max_indices])
    elif function_id == 5:
        gradient = np.zeros_like(z)
        residual = np.square(z[:, :-1]) - z[:, 1:]
        gradient[:, :-1] += 400.0 * z[:, :-1] * residual
        gradient[:, :-1] += 2.0 * (z[:, :-1] - 1.0)
        gradient[:, 1:] -= 200.0 * residual
    else:
        raise ValueError(f"unsupported POM TF{function_id}")
    if not np.isfinite(gradient).all():
        raise FloatingPointError("POM TF gradient is non-finite")
    return gradient


def _latin_hypercube(
    population_size: int,
    dim: int,
    rng: np.random.Generator,
) -> np.ndarray:
    unit = (
        np.arange(population_size, dtype=np.float64)[:, None] + rng.random((population_size, dim))
    ) / float(population_size)
    for coordinate in range(dim):
        rng.shuffle(unit[:, coordinate])
    return unit


def run_projected_lion(
    *,
    problem: POMTFProblem,
    seed: int,
    config: ProjectedLionConfig = ProjectedLionConfig(),
) -> tuple[list[tuple[np.ndarray, np.ndarray]], np.ndarray]:

    n = config.population_size
    dim = problem.record.dim
    if config.max_fes != 10_000 or n != 100:
        raise ValueError("the supervision protocol requires population100/10000 FEs")
    rng = np.random.default_rng(int(seed))
    lower = np.asarray(problem.lb, dtype=np.float64)
    upper = np.asarray(problem.ub, dtype=np.float64)
    span = upper - lower
    parent = lower + _latin_hypercube(n, dim, rng) * span
    parent_fitness = np.asarray(problem.eval(parent), dtype=np.float64)
    momentum = np.zeros_like(parent)
    history = [(parent.copy(), parent_fitness.copy())]
    fes = n
    fes_by_state = [fes]
    while fes < config.max_fes:
        gradient = pom_tf_gradient(problem, parent) * span[None, :]
        rms = np.sqrt(np.mean(np.square(gradient), axis=1, keepdims=True))
        gradient = gradient / np.maximum(rms, 1.0e-12)
        gradient = np.clip(
            gradient,
            -config.gradient_clip,
            config.gradient_clip,
        )
        update = np.sign(config.beta1 * momentum + (1.0 - config.beta1) * gradient)
        next_momentum = config.beta2 * momentum + (1.0 - config.beta2) * gradient
        progress = min(max(fes / float(config.max_fes), 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        learning_rate = config.learning_rate * (
            config.minimum_learning_rate_ratio + (1.0 - config.minimum_learning_rate_ratio) * cosine
        )
        normalized_parent = np.clip((parent - lower) / span, 0.0, 1.0)
        normalized_child = np.clip(
            normalized_parent - learning_rate * update,
            0.0,
            1.0,
        )
        child = lower + normalized_child * span
        child_fitness = np.asarray(problem.eval(child), dtype=np.float64)
        fes += n
        pool_x = np.vstack((parent, child))
        pool_fitness = np.concatenate((parent_fitness, child_fitness))
        pool_momentum = np.vstack((next_momentum, next_momentum))
        order = np.argsort(pool_fitness, kind="stable")[:n]
        parent = pool_x[order].copy()
        parent_fitness = pool_fitness[order].copy()
        momentum = pool_momentum[order].copy()
        history.append((parent.copy(), parent_fitness.copy()))
        fes_by_state.append(fes)
    if len(history) != 100 or fes != config.max_fes:
        raise RuntimeError(f"Projected-Lion produced states={len(history)} FEs={fes}")
    return history, np.asarray(fes_by_state, dtype=np.int64)


def population_history_to_supervision(
    *,
    history: Sequence[tuple[np.ndarray, np.ndarray]],
    lower: np.ndarray,
    upper: np.ndarray,
    fes_by_state: np.ndarray,
    algorithm_fes: int,
) -> GTDESupervisionTrajectory:

    if len(history) != 100:
        raise ValueError(f"expected exactly 100 population states, got {len(history)}")
    if np.asarray(fes_by_state).shape != (100,):
        raise ValueError("fes_by_state must have shape (100,)")
    ordered_populations: list[np.ndarray] = []
    ordered_fitnesses: list[np.ndarray] = []
    for state_index, (population, fitness) in enumerate(history):
        x = np.asarray(population, dtype=np.float64)
        y = np.asarray(fitness, dtype=np.float64).reshape(-1)
        if x.ndim != 2 or x.shape[0] != 100 or y.shape != (100,):
            raise ValueError(
                f"state {state_index} has shapes population={x.shape}, fitness={y.shape}"
            )
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise FloatingPointError(f"state {state_index} is non-finite")
        order = np.argsort(y, kind="stable")
        ordered_populations.append(x[order])
        ordered_fitnesses.append(y[order])
    normalized = np.stack(
        [normalize_population(x, lower, upper) for x in ordered_populations],
        axis=0,
    ).astype(np.float32)
    fitnesses = np.stack(ordered_fitnesses, axis=0).astype(np.float32)
    teacher_delta = np.diff(normalized, axis=0).astype(np.float32)
    transitions, population_size, dim = teacher_delta.shape
    crossover = np.ones((transitions, population_size, dim), dtype=np.bool_)
    repair = np.zeros_like(crossover)
    candidate_fitness = fitnesses[1:].copy()
    accepted = candidate_fitness <= fitnesses[:-1]
    moved = np.any(np.abs(teacher_delta) > 1.0e-12, axis=-1)
    best_indices = np.zeros(transitions, dtype=np.int16)
    label_kinds = np.full(
        (transitions, population_size),
        LABEL_NONBEST,
        dtype=np.uint8,
    )
    label_kinds[:, 0] = LABEL_BEST_AGGREGATE
    float_labels = np.full((transitions, population_size), np.nan, dtype=np.float32)
    donor_labels = np.full((transitions, population_size), -1, dtype=np.int16)
    return GTDESupervisionTrajectory(
        normalized_populations=normalized,
        fitnesses=fitnesses,
        moved=moved,
        fes_by_state=np.asarray(fes_by_state, dtype=np.int64),
        teacher_deltas=teacher_delta,
        crossover_masks=crossover,
        bound_repair_masks=repair,
        candidate_fitnesses=candidate_fitness,
        selection_accepted=accepted,
        best_indices=best_indices,
        f_values=float_labels,
        cr_values=float_labels.copy(),
        r1_indices=donor_labels,
        r2_indices=donor_labels.copy(),
        label_kinds=label_kinds,
        algorithm_fes=int(algorithm_fes),
        actual_objective_rows=int(algorithm_fes),
    )


def resample_population_history_by_fes(
    *,
    history: Sequence[tuple[np.ndarray, np.ndarray]],
    history_fes: np.ndarray,
    target_fes: np.ndarray,
) -> list[tuple[np.ndarray, np.ndarray]]:

    observed = np.asarray(history_fes, dtype=np.int64)
    targets = np.asarray(target_fes, dtype=np.int64)
    if observed.shape != (len(history),):
        raise ValueError("history_fes length differs from population history")
    if targets.ndim != 1 or targets.size < 2:
        raise ValueError("target_fes must be a one-dimensional checkpoint grid")
    if np.any(np.diff(observed) <= 0) or np.any(np.diff(targets) <= 0):
        raise ValueError("FE checkpoints must be strictly increasing")
    if observed[0] > targets[0] or observed[-1] < targets[-1]:
        raise ValueError(
            f"observed FE range [{observed[0]},{observed[-1]}] does not cover "
            f"targets [{targets[0]},{targets[-1]}]"
        )
    indices = np.searchsorted(observed, targets, side="right") - 1
    return [history[int(index)] for index in indices]


__all__ = [
    "ProjectedLionConfig",
    "pom_tf_gradient",
    "population_history_to_supervision",
    "resample_population_history_by_fes",
    "run_projected_lion",
]
