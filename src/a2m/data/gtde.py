from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
from scipy.stats import qmc


@dataclass(frozen=True)
class GTDEConfig:
    population_size: int = 100
    n_gt: int = 200
    mu_f: float = 0.7
    sigma_f: float = 0.5
    mu_cr: float = 0.5
    sigma_cr: float = 0.5
    p_m: float = 0.01
    p_j_mean: float = 0.01
    p_j_std: float = 0.01

    @property
    def full_transition_fes(self) -> int:
        return self.n_gt + self.population_size - 1

    def validate(self) -> None:
        if self.population_size < 3:
            raise ValueError("population_size must be at least 3")
        if self.n_gt < 1:
            raise ValueError("n_gt must be positive")
        if min(self.sigma_f, self.sigma_cr, self.p_m, self.p_j_mean, self.p_j_std) < 0:
            raise ValueError("GTDE scale/probability settings must be non-negative")


@dataclass(frozen=True)
class GTDETrajectory:
    normalized_populations: np.ndarray
    fitnesses: np.ndarray
    moved: np.ndarray
    fes_by_state: np.ndarray
    algorithm_fes: int
    actual_objective_rows: int


@dataclass(frozen=True)
class GTDEBudgetResult:
    initial_best: float
    final_best: float
    algorithm_fes: int
    actual_objective_rows: int
    completed_transitions: int
    partial_transition: bool


def stable_run_seed(*, base_seed: int, problem_id: str, repeat_id: int) -> int:
    payload = f"DesignX-GTDE|{int(base_seed)}|{problem_id}|{int(repeat_id)}".encode()
    return int.from_bytes(hashlib.blake2s(payload, digest_size=8).digest(), "little")


def _bounds(problem: object, dim: int) -> tuple[np.ndarray, np.ndarray]:
    lower = np.asarray(problem.lb, dtype=np.float64)
    upper = np.asarray(problem.ub, dtype=np.float64)
    if lower.ndim == 0:
        lower = np.full(dim, float(lower), dtype=np.float64)
    else:
        lower = lower.reshape(-1)
    if upper.ndim == 0:
        upper = np.full(dim, float(upper), dtype=np.float64)
    else:
        upper = upper.reshape(-1)
    if lower.shape != (dim,) or upper.shape != (dim,):
        raise ValueError(f"DesignX bounds must have dim={dim}; got {lower.shape}/{upper.shape}")
    if not np.all(upper > lower):
        raise ValueError("DesignX upper bounds must exceed lower bounds")
    return lower, upper


def normalize_population(
    population: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> np.ndarray:
    scale = np.maximum(upper - lower, 1.0e-12)
    normalized = 2.0 * (np.asarray(population, dtype=np.float64) - lower) / scale - 1.0
    return np.clip(normalized, -1.0, 1.0)


def _evaluate_many(problem: object, population: np.ndarray) -> np.ndarray:
    rows = np.asarray(population, dtype=np.float64)
    if rows.ndim != 2:
        raise ValueError(f"population must be 2D, got {rows.shape}")
    values = np.asarray(problem.eval(rows), dtype=np.float64).reshape(-1)
    if values.shape != (rows.shape[0],):
        raise ValueError(
            f"DesignX objective returned shape={values.shape}; expected {(rows.shape[0],)}"
        )
    if not np.isfinite(values).all():
        raise FloatingPointError("DesignX objective produced non-finite fitness values")
    return values


def _evaluate_one(problem: object, candidate: np.ndarray) -> float:
    value = float(problem.eval(np.asarray(candidate, dtype=np.float64)))
    if not np.isfinite(value):
        raise FloatingPointError("DesignX objective produced a non-finite fitness value")
    return value


def _random_reset_repair(
    candidate: np.ndarray,
    *,
    rng: np.random.Generator,
    lower: np.ndarray,
    upper: np.ndarray,
) -> np.ndarray:
    repaired = np.asarray(candidate, dtype=np.float64).copy()
    invalid = (repaired < lower) | (repaired > upper)
    if bool(np.any(invalid)):
        repaired[invalid] = rng.uniform(lower[invalid], upper[invalid])
    return repaired


def _targeting_vector(
    *,
    population: np.ndarray,
    x_best: np.ndarray,
    rng: np.random.Generator,
    lower: np.ndarray,
    upper: np.ndarray,
    p_m: float,
) -> np.ndarray:
    pop_size, dim = population.shape
    f_value = float(np.clip(rng.normal(0.5, 0.1), 0.0, 2.0))
    r1, r2 = rng.choice(pop_size, size=2, replace=False)
    x_random = rng.uniform(lower, upper)
    mutant = x_best + f_value * (population[int(r1)] - population[int(r2)])
    random_best = x_best + f_value * (population[int(r1)] - x_random)
    strategy_mask = rng.random(dim) < float(p_m)
    target = np.where(strategy_mask, random_best, mutant)
    return _random_reset_repair(target, rng=rng, lower=lower, upper=upper)


def _make_nonbest_trial(
    *,
    index: int,
    best_index: int,
    x_best: np.ndarray,
    population: np.ndarray,
    rng: np.random.Generator,
    lower: np.ndarray,
    upper: np.ndarray,
    config: GTDEConfig,
) -> np.ndarray:
    pop_size, dim = population.shape
    f_value = float(np.clip(rng.normal(config.mu_f, config.sigma_f), 0.0, 2.0))
    cr_value = float(np.clip(rng.normal(config.mu_cr, config.sigma_cr), 0.0, 1.0))
    all_indices = np.arange(pop_size)
    candidates = all_indices[(all_indices != index) & (all_indices != best_index)]
    if candidates.size < 2:
        candidates = all_indices[all_indices != index]
    r1, r2 = rng.choice(candidates, size=2, replace=False)
    raw_mutant = (
        population[index]
        + f_value * (x_best - population[index])
        + f_value * (population[int(r1)] - population[int(r2)])
    )
    mutant = _random_reset_repair(raw_mutant, rng=rng, lower=lower, upper=upper)
    crossover = rng.random(dim) < cr_value
    crossover[int(rng.integers(0, dim))] = True
    return np.where(crossover, mutant, population[index])


def _apply_nonbest_group(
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
) -> int:
    if not indices:
        return 0
    trials = np.stack(
        [
            _make_nonbest_trial(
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
        ],
        axis=0,
    )
    values = _evaluate_many(problem, trials)
    for row, index in enumerate(indices):
        if values[row] <= fitness[index]:
            new_population[index] = trials[row]
            new_fitness[index] = values[row]
    return len(indices)


def _apply_best_search(
    *,
    steps: int,
    population: np.ndarray,
    x_best: np.ndarray,
    best_fitness: float,
    problem: object,
    rng: np.random.Generator,
    lower: np.ndarray,
    upper: np.ndarray,
    config: GTDEConfig,
) -> tuple[np.ndarray, float, int]:
    actual_objective_rows = 0
    for _ in range(int(steps)):
        p_j = np.clip(
            rng.normal(config.p_j_mean, config.p_j_std, population.shape[1]),
            0.0,
            1.0,
        )
        bottleneck = rng.random(population.shape[1]) < p_j
        targeting = _targeting_vector(
            population=population,
            x_best=x_best,
            rng=rng,
            lower=lower,
            upper=upper,
            p_m=config.p_m,
        )
        candidate = x_best.copy()
        candidate[bottleneck] = targeting[bottleneck]

        if np.array_equal(candidate, x_best):
            value = best_fitness
        else:
            value = _evaluate_one(problem, candidate)
            actual_objective_rows += 1
        if value < best_fitness:
            x_best = candidate
            best_fitness = value
    return x_best, best_fitness, actual_objective_rows


def _initial_state(
    *,
    problem: object,
    dim: int,
    seed: int,
    config: GTDEConfig,
) -> tuple[np.ndarray, np.ndarray, np.random.Generator, np.ndarray, np.ndarray]:
    config.validate()
    lower, upper = _bounds(problem, dim)
    sampler = qmc.LatinHypercube(d=dim, seed=int(seed))
    population = qmc.scale(sampler.random(config.population_size), lower, upper).astype(np.float64)
    fitness = _evaluate_many(problem, population)
    rng = np.random.default_rng(int(seed))
    return population, fitness, rng, lower, upper


def _full_transition(
    *,
    population: np.ndarray,
    fitness: np.ndarray,
    problem: object,
    rng: np.random.Generator,
    lower: np.ndarray,
    upper: np.ndarray,
    config: GTDEConfig,
) -> tuple[np.ndarray, np.ndarray, int]:
    best_index = int(np.argmin(fitness))
    x_best = population[best_index].copy()
    best_fitness = float(fitness[best_index])
    new_population = population.copy()
    new_fitness = fitness.copy()
    actual_rows = _apply_nonbest_group(
        indices=list(range(0, best_index)),
        best_index=best_index,
        x_best=x_best,
        population=population,
        fitness=fitness,
        new_population=new_population,
        new_fitness=new_fitness,
        problem=problem,
        rng=rng,
        lower=lower,
        upper=upper,
        config=config,
    )
    x_best, best_fitness, best_actual_rows = _apply_best_search(
        steps=config.n_gt,
        population=population,
        x_best=x_best,
        best_fitness=best_fitness,
        problem=problem,
        rng=rng,
        lower=lower,
        upper=upper,
        config=config,
    )
    actual_rows += best_actual_rows
    new_population[best_index] = x_best
    new_fitness[best_index] = best_fitness
    actual_rows += _apply_nonbest_group(
        indices=list(range(best_index + 1, config.population_size)),
        best_index=best_index,
        x_best=x_best,
        population=population,
        fitness=fitness,
        new_population=new_population,
        new_fitness=new_fitness,
        problem=problem,
        rng=rng,
        lower=lower,
        upper=upper,
        config=config,
    )
    return new_population, new_fitness, actual_rows


def generate_gtde_trajectory(
    *,
    problem: object,
    dim: int,
    seed: int,
    config: GTDEConfig,
    population_states: int = 100,
) -> GTDETrajectory:
    if population_states < 2:
        raise ValueError("population_states must be at least 2")
    problem.reset()
    population, fitness, rng, lower, upper = _initial_state(
        problem=problem,
        dim=dim,
        seed=seed,
        config=config,
    )
    normalized = np.empty((population_states, config.population_size, dim), dtype=np.float32)
    fitnesses = np.empty((population_states, config.population_size), dtype=np.float32)
    moved = np.empty((population_states - 1, config.population_size), dtype=np.bool_)
    fes_by_state = np.empty(population_states, dtype=np.int64)
    normalized[0] = normalize_population(population, lower, upper)
    fitnesses[0] = fitness
    fes_by_state[0] = config.population_size
    actual_objective_rows = config.population_size
    for state_index in range(1, population_states):
        previous = population
        population, fitness, actual_rows = _full_transition(
            population=population,
            fitness=fitness,
            problem=problem,
            rng=rng,
            lower=lower,
            upper=upper,
            config=config,
        )
        actual_objective_rows += actual_rows
        normalized[state_index] = normalize_population(population, lower, upper)
        fitnesses[state_index] = fitness
        moved[state_index - 1] = np.any(population != previous, axis=1)
        fes_by_state[state_index] = (
            config.population_size + state_index * config.full_transition_fes
        )
    return GTDETrajectory(
        normalized_populations=normalized,
        fitnesses=fitnesses,
        moved=moved,
        fes_by_state=fes_by_state,
        algorithm_fes=int(fes_by_state[-1]),
        actual_objective_rows=int(actual_objective_rows),
    )


def run_gtde_budget(
    *,
    problem: object,
    dim: int,
    seed: int,
    config: GTDEConfig,
    max_fes: int = 10_000,
) -> GTDEBudgetResult:
    if max_fes < config.population_size:
        raise ValueError("max_fes must cover the initial population")
    problem.reset()
    population, fitness, rng, lower, upper = _initial_state(
        problem=problem,
        dim=dim,
        seed=seed,
        config=config,
    )
    initial_best = float(np.min(fitness))
    algorithm_fes = config.population_size
    actual_objective_rows = config.population_size
    completed_transitions = 0
    partial_transition = False
    while algorithm_fes < max_fes:
        remaining = max_fes - algorithm_fes
        if remaining >= config.full_transition_fes:
            population, fitness, actual_rows = _full_transition(
                population=population,
                fitness=fitness,
                problem=problem,
                rng=rng,
                lower=lower,
                upper=upper,
                config=config,
            )
            actual_objective_rows += actual_rows
            algorithm_fes += config.full_transition_fes
            completed_transitions += 1
            continue

        partial_transition = True
        best_index = int(np.argmin(fitness))
        x_best = population[best_index].copy()
        best_fitness = float(fitness[best_index])
        new_population = population.copy()
        new_fitness = fitness.copy()
        before = list(range(0, best_index))[:remaining]
        actual_objective_rows += _apply_nonbest_group(
            indices=before,
            best_index=best_index,
            x_best=x_best,
            population=population,
            fitness=fitness,
            new_population=new_population,
            new_fitness=new_fitness,
            problem=problem,
            rng=rng,
            lower=lower,
            upper=upper,
            config=config,
        )
        algorithm_fes += len(before)
        remaining = max_fes - algorithm_fes
        if remaining > 0 and len(before) == best_index:
            best_steps = min(config.n_gt, remaining)
            x_best, best_fitness, best_rows = _apply_best_search(
                steps=best_steps,
                population=population,
                x_best=x_best,
                best_fitness=best_fitness,
                problem=problem,
                rng=rng,
                lower=lower,
                upper=upper,
                config=config,
            )
            actual_objective_rows += best_rows
            algorithm_fes += best_steps
            new_population[best_index] = x_best
            new_fitness[best_index] = best_fitness
        remaining = max_fes - algorithm_fes
        if remaining > 0 and algorithm_fes < max_fes:
            after = list(range(best_index + 1, config.population_size))[:remaining]
            actual_objective_rows += _apply_nonbest_group(
                indices=after,
                best_index=best_index,
                x_best=x_best,
                population=population,
                fitness=fitness,
                new_population=new_population,
                new_fitness=new_fitness,
                problem=problem,
                rng=rng,
                lower=lower,
                upper=upper,
                config=config,
            )
            algorithm_fes += len(after)
        population, fitness = new_population, new_fitness
    if algorithm_fes != max_fes:
        raise RuntimeError(f"GTDE budget accounting ended at {algorithm_fes}, expected {max_fes}")
    return GTDEBudgetResult(
        initial_best=initial_best,
        final_best=float(np.min(fitness)),
        algorithm_fes=algorithm_fes,
        actual_objective_rows=int(actual_objective_rows),
        completed_transitions=completed_transitions,
        partial_transition=partial_transition,
    )
