from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .gtde import (
    GTDEConfig,
    _apply_best_search,
    _evaluate_many,
    _initial_state,
    _random_reset_repair,
    normalize_population,
)

LABEL_NONBEST = np.uint8(0)
LABEL_BEST_AGGREGATE = np.uint8(1)


@dataclass(frozen=True)
class GTDESupervisionTrajectory:
    normalized_populations: np.ndarray
    fitnesses: np.ndarray
    moved: np.ndarray
    fes_by_state: np.ndarray
    teacher_deltas: np.ndarray
    crossover_masks: np.ndarray
    bound_repair_masks: np.ndarray
    candidate_fitnesses: np.ndarray
    selection_accepted: np.ndarray
    best_indices: np.ndarray
    f_values: np.ndarray
    cr_values: np.ndarray
    r1_indices: np.ndarray
    r2_indices: np.ndarray
    label_kinds: np.ndarray
    algorithm_fes: int
    actual_objective_rows: int


@dataclass(frozen=True)
class _TrialTrace:
    candidate: np.ndarray
    repaired_mutant: np.ndarray
    crossover_mask: np.ndarray
    bound_repair_mask: np.ndarray
    f_value: float
    cr_value: float
    r1_index: int
    r2_index: int


def _make_trial_trace(
    *,
    index: int,
    best_index: int,
    x_best: np.ndarray,
    population: np.ndarray,
    rng: np.random.Generator,
    lower: np.ndarray,
    upper: np.ndarray,
    config: GTDEConfig,
) -> _TrialTrace:
    population_size, dim = population.shape
    f_value = float(np.clip(rng.normal(config.mu_f, config.sigma_f), 0.0, 2.0))
    cr_value = float(np.clip(rng.normal(config.mu_cr, config.sigma_cr), 0.0, 1.0))
    all_indices = np.arange(population_size)
    donor_candidates = all_indices[(all_indices != index) & (all_indices != best_index)]
    if donor_candidates.size < 2:
        donor_candidates = all_indices[all_indices != index]
    r1, r2 = rng.choice(donor_candidates, size=2, replace=False)
    raw_mutant = (
        population[index]
        + f_value * (x_best - population[index])
        + f_value * (population[int(r1)] - population[int(r2)])
    )
    repair_mask = (raw_mutant < lower) | (raw_mutant > upper)
    repaired_mutant = _random_reset_repair(
        raw_mutant,
        rng=rng,
        lower=lower,
        upper=upper,
    )
    crossover_mask = rng.random(dim) < cr_value
    crossover_mask[int(rng.integers(0, dim))] = True
    candidate = np.where(crossover_mask, repaired_mutant, population[index])
    return _TrialTrace(
        candidate=candidate,
        repaired_mutant=repaired_mutant,
        crossover_mask=crossover_mask,
        bound_repair_mask=repair_mask,
        f_value=f_value,
        cr_value=cr_value,
        r1_index=int(r1),
        r2_index=int(r2),
    )


def _apply_traced_group(
    *,
    indices: list[int],
    best_index: int,
    x_best: np.ndarray,
    population: np.ndarray,
    fitness: np.ndarray,
    new_population: np.ndarray,
    new_fitness: np.ndarray,
    problem: object,
    rng: np.random.Generator,
    lower: np.ndarray,
    upper: np.ndarray,
    config: GTDEConfig,
    teacher_mutants: np.ndarray,
    crossover_masks: np.ndarray,
    repair_masks: np.ndarray,
    candidate_fitnesses: np.ndarray,
    accepted: np.ndarray,
    f_values: np.ndarray,
    cr_values: np.ndarray,
    r1_indices: np.ndarray,
    r2_indices: np.ndarray,
) -> int:
    if not indices:
        return 0
    traces = [
        _make_trial_trace(
            index=index,
            best_index=best_index,
            x_best=x_best,
            population=population,
            rng=rng,
            lower=lower,
            upper=upper,
            config=config,
        )
        for index in indices
    ]
    candidates = np.stack([trace.candidate for trace in traces], axis=0)
    values = _evaluate_many(problem, candidates)
    for row, (index, trace) in enumerate(zip(indices, traces)):
        teacher_mutants[index] = trace.repaired_mutant
        crossover_masks[index] = trace.crossover_mask
        repair_masks[index] = trace.bound_repair_mask
        candidate_fitnesses[index] = values[row]
        accepted[index] = values[row] <= fitness[index]
        f_values[index] = trace.f_value
        cr_values[index] = trace.cr_value
        r1_indices[index] = trace.r1_index
        r2_indices[index] = trace.r2_index
        if accepted[index]:
            new_population[index] = trace.candidate
            new_fitness[index] = values[row]
    return len(indices)


def generate_gtde_supervision_trajectory(
    *,
    problem: object,
    dim: int,
    seed: int,
    config: GTDEConfig,
    population_states: int = 100,
) -> GTDESupervisionTrajectory:
    if population_states < 2:
        raise ValueError("population_states must be at least 2")
    problem.reset()
    population, fitness, rng, lower, upper = _initial_state(
        problem=problem,
        dim=dim,
        seed=seed,
        config=config,
    )
    transitions = population_states - 1
    population_size = config.population_size
    normalized = np.empty((population_states, population_size, dim), dtype=np.float32)
    fitnesses = np.empty((population_states, population_size), dtype=np.float32)
    moved = np.empty((transitions, population_size), dtype=np.bool_)
    fes_by_state = np.empty(population_states, dtype=np.int64)
    teacher_deltas = np.empty((transitions, population_size, dim), dtype=np.float32)
    crossover_masks = np.empty((transitions, population_size, dim), dtype=np.bool_)
    repair_masks = np.empty_like(crossover_masks)
    candidate_fitnesses = np.empty((transitions, population_size), dtype=np.float32)
    selection_accepted = np.empty((transitions, population_size), dtype=np.bool_)
    best_indices = np.empty(transitions, dtype=np.int16)
    f_values = np.full((transitions, population_size), np.nan, dtype=np.float32)
    cr_values = np.full_like(f_values, np.nan)
    r1_indices = np.full((transitions, population_size), -1, dtype=np.int16)
    r2_indices = np.full_like(r1_indices, -1)
    label_kinds = np.full((transitions, population_size), LABEL_NONBEST, dtype=np.uint8)

    normalized[0] = normalize_population(population, lower, upper)
    fitnesses[0] = fitness
    fes_by_state[0] = population_size
    actual_objective_rows = population_size
    for transition_index in range(transitions):
        parent_population = population.copy()
        parent_fitness = fitness.copy()
        best_index = int(np.argmin(parent_fitness))
        best_indices[transition_index] = best_index
        x_best = parent_population[best_index].copy()
        best_fitness = float(parent_fitness[best_index])
        new_population = parent_population.copy()
        new_fitness = parent_fitness.copy()
        teacher_mutants = np.empty_like(parent_population)
        crossover = np.empty_like(parent_population, dtype=np.bool_)
        repair = np.empty_like(crossover)
        candidate_y = np.empty(population_size, dtype=np.float64)
        accepted = np.empty(population_size, dtype=np.bool_)
        transition_f = np.full(population_size, np.nan, dtype=np.float64)
        transition_cr = np.full(population_size, np.nan, dtype=np.float64)
        transition_r1 = np.full(population_size, -1, dtype=np.int16)
        transition_r2 = np.full(population_size, -1, dtype=np.int16)

        actual_rows = _apply_traced_group(
            indices=list(range(best_index)),
            best_index=best_index,
            x_best=x_best,
            population=parent_population,
            fitness=parent_fitness,
            new_population=new_population,
            new_fitness=new_fitness,
            problem=problem,
            rng=rng,
            lower=lower,
            upper=upper,
            config=config,
            teacher_mutants=teacher_mutants,
            crossover_masks=crossover,
            repair_masks=repair,
            candidate_fitnesses=candidate_y,
            accepted=accepted,
            f_values=transition_f,
            cr_values=transition_cr,
            r1_indices=transition_r1,
            r2_indices=transition_r2,
        )
        x_best, best_fitness, best_rows = _apply_best_search(
            steps=config.n_gt,
            population=parent_population,
            x_best=x_best,
            best_fitness=best_fitness,
            problem=problem,
            rng=rng,
            lower=lower,
            upper=upper,
            config=config,
        )
        actual_rows += best_rows
        teacher_mutants[best_index] = x_best

        crossover[best_index] = True
        repair[best_index] = False
        candidate_y[best_index] = best_fitness
        accepted[best_index] = best_fitness <= parent_fitness[best_index]
        label_kinds[transition_index, best_index] = LABEL_BEST_AGGREGATE
        new_population[best_index] = x_best
        new_fitness[best_index] = best_fitness
        actual_rows += _apply_traced_group(
            indices=list(range(best_index + 1, population_size)),
            best_index=best_index,
            x_best=x_best,
            population=parent_population,
            fitness=parent_fitness,
            new_population=new_population,
            new_fitness=new_fitness,
            problem=problem,
            rng=rng,
            lower=lower,
            upper=upper,
            config=config,
            teacher_mutants=teacher_mutants,
            crossover_masks=crossover,
            repair_masks=repair,
            candidate_fitnesses=candidate_y,
            accepted=accepted,
            f_values=transition_f,
            cr_values=transition_cr,
            r1_indices=transition_r1,
            r2_indices=transition_r2,
        )

        parent_normalized = normalize_population(parent_population, lower, upper)
        mutant_normalized = normalize_population(teacher_mutants, lower, upper)
        teacher_deltas[transition_index] = mutant_normalized - parent_normalized
        crossover_masks[transition_index] = crossover
        repair_masks[transition_index] = repair
        candidate_fitnesses[transition_index] = candidate_y
        selection_accepted[transition_index] = accepted
        f_values[transition_index] = transition_f
        cr_values[transition_index] = transition_cr
        r1_indices[transition_index] = transition_r1
        r2_indices[transition_index] = transition_r2

        population, fitness = new_population, new_fitness
        normalized[transition_index + 1] = normalize_population(population, lower, upper)
        fitnesses[transition_index + 1] = fitness
        moved[transition_index] = np.any(population != parent_population, axis=1)
        fes_by_state[transition_index + 1] = (
            population_size + (transition_index + 1) * config.full_transition_fes
        )
        actual_objective_rows += actual_rows

    return GTDESupervisionTrajectory(
        normalized_populations=normalized,
        fitnesses=fitnesses,
        moved=moved,
        fes_by_state=fes_by_state,
        teacher_deltas=teacher_deltas,
        crossover_masks=crossover_masks,
        bound_repair_masks=repair_masks,
        candidate_fitnesses=candidate_fitnesses,
        selection_accepted=selection_accepted,
        best_indices=best_indices,
        f_values=f_values,
        cr_values=cr_values,
        r1_indices=r1_indices,
        r2_indices=r2_indices,
        label_kinds=label_kinds,
        algorithm_fes=int(fes_by_state[-1]),
        actual_objective_rows=int(actual_objective_rows),
    )
