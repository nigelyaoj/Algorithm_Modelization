from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from a2m.policy.history_mutation import (
    HistoryMutationConfig,
    HistoryTransformerMutation,
    align_history_to_current_fitness,
)
from a2m.policy.model import one_to_one_greedy_selection

A2M_CONTINUE_CHECKPOINT_FORMAT = "pom_origin_history_transformer_metagbt_v1"
A2M_PRETRAIN_CHECKPOINT_FORMAT = "history_pom_three_teacher_r0_coordinate_set_learnedcr_v1"
A2M_CONTINUE_POPULATION_SIZE = 100
A2M_CONTINUE_HISTORY_LENGTH = 5


@dataclass(frozen=True)
class A2MContinueRun:
    fes: int
    generations: int
    elapsed_seconds: float
    fe: np.ndarray
    best_raw: np.ndarray
    regret: np.ndarray
    generation_best_raw: np.ndarray
    optimum: float | None
    initial_best_raw: float
    accepted_total: int
    population_size: int
    history_length: int
    checkpoint: str
    checkpoint_format: str
    num_network_params: int
    torch_device: str
    inference_dtype: str
    autocast_dtype: str | None


@dataclass(frozen=True)
class _Runtime:
    model: HistoryTransformerMutation
    device: torch.device
    checkpoint_name: str
    checkpoint_format: str


_RUNTIME_CACHE: dict[tuple[str, str], _Runtime] = {}


def _checkpoint_name(checkpoint: Any) -> str:
    return str(getattr(checkpoint, "name", str(checkpoint).rsplit("/", 1)[-1]))


def _load_runtime_any(checkpoint: Any, requested_device: str) -> _Runtime:
    device = torch.device(requested_device)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError(
            "A2M_continue supports execution devices 'cpu' and 'cuda:<id>'; "
            f"got {requested_device!r}"
        )
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"A2M_continue requested unavailable device: {requested_device}")
    cache_key = (str(checkpoint), str(device))
    cached = _RUNTIME_CACHE.get(cache_key)
    if cached is not None:
        return cached

    with checkpoint.open("rb") as handle:
        payload = torch.load(handle, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise ValueError("A2M checkpoint must contain a dictionary")
    checkpoint_format = str(payload.get("format", ""))
    if not checkpoint_format:
        raise ValueError("A2M checkpoint is missing its format identifier")
    raw_config = payload.get("model_config")
    state_dict = payload.get("model")
    if not isinstance(raw_config, dict) or not isinstance(state_dict, dict):
        raise ValueError("A2M checkpoint is missing model config or weights")
    config = HistoryMutationConfig(**raw_config)
    if config.population_size != A2M_CONTINUE_POPULATION_SIZE:
        raise ValueError("A2M_continue checkpoint population size must be exactly 100")
    if config.history_length != A2M_CONTINUE_HISTORY_LENGTH:
        raise ValueError("A2M_continue checkpoint history length must be exactly 5")

    previous_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float32)
        model = HistoryTransformerMutation(config)
    finally:
        torch.set_default_dtype(previous_dtype)
    model.load_state_dict(state_dict, strict=True)
    model.eval().requires_grad_(False).to(device=device, dtype=torch.float32)
    runtime = _Runtime(
        model=model,
        device=device,
        checkpoint_name=_checkpoint_name(checkpoint),
        checkpoint_format=checkpoint_format,
    )
    _RUNTIME_CACHE[cache_key] = runtime
    return runtime


def _load_runtime(checkpoint: Any, requested_device: str) -> _Runtime:

    runtime = _load_runtime_any(checkpoint, requested_device)
    if runtime.checkpoint_format != A2M_CONTINUE_CHECKPOINT_FORMAT:
        raise ValueError("Unsupported A2M policy checkpoint format")
    return runtime


class _ProblemAdapter:
    def __init__(self, problem: Any, device: torch.device) -> None:
        self.problem = problem
        self.device = device
        lower = np.broadcast_to(np.asarray(problem.lb, dtype=np.float64), (problem.dim,)).copy()
        upper = np.broadcast_to(np.asarray(problem.ub, dtype=np.float64), (problem.dim,)).copy()
        if not np.all(np.isfinite(lower)) or not np.all(np.isfinite(upper)):
            raise ValueError("A2M_continue requires finite benchmark bounds")
        if np.any(lower >= upper):
            raise ValueError("A2M_continue requires lower bounds below upper bounds")
        self.lower = torch.as_tensor(lower, dtype=torch.float32, device=device)
        self.upper = torch.as_tensor(upper, dtype=torch.float32, device=device)

    def evaluate(self, population: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        expected = (1, A2M_CONTINUE_POPULATION_SIZE, self.problem.dim)
        if tuple(population.shape) != expected:
            raise ValueError(
                f"A2M_continue population shape is {tuple(population.shape)}; expected {expected}"
            )
        if population.device != self.device:
            raise ValueError(
                f"A2M_continue population is on {population.device}; expected {self.device}"
            )
        if not bool(torch.isfinite(population).all()):
            raise FloatingPointError("A2M_continue generated a NaN/Inf population")
        repaired = torch.maximum(torch.minimum(population, self.upper), self.lower)
        if self.problem.differentiable_objective is not None:
            fitness = self.problem.eval_differentiable(repaired)
        else:
            fitness = self.problem.eval(repaired)
        fitness = torch.as_tensor(fitness, dtype=torch.float32, device=self.device).reshape(
            1, A2M_CONTINUE_POPULATION_SIZE
        )
        if not bool(torch.isfinite(fitness).all()):
            raise FloatingPointError("A2M_continue received NaN/Inf fitness")
        return repaired, fitness


def run_a2m_continue(
    *,
    problem: Any,
    checkpoint: Any,
    seed: int,
    budget: int,
    generation_cap: int,
    requested_device: str,
    _runtime: _Runtime | None = None,
) -> A2MContinueRun:

    if budget < A2M_CONTINUE_POPULATION_SIZE:
        raise ValueError(
            f"A2M_continue needs at least one complete population (100 FE); budget is {budget}"
        )
    if generation_cap < 0:
        raise ValueError("A2M_continue generation cap must be non-negative")
    generations = min(
        generation_cap,
        (budget - A2M_CONTINUE_POPULATION_SIZE) // A2M_CONTINUE_POPULATION_SIZE,
    )
    runtime = _load_runtime(checkpoint, requested_device) if _runtime is None else _runtime
    model = runtime.model
    device = runtime.device
    adapter = _ProblemAdapter(problem, device)

    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    problem.reset()
    started = time.perf_counter()
    population = (
        torch.rand(
            (1, A2M_CONTINUE_POPULATION_SIZE, problem.dim),
            dtype=torch.float32,
            device=device,
        )
        * (adapter.upper - adapter.lower)
        + adapter.lower
    )
    population, fitness = adapter.evaluate(population)
    history_x = [population] * A2M_CONTINUE_HISTORY_LENGTH
    history_y = [fitness] * A2M_CONTINUE_HISTORY_LENGTH
    true_dim = torch.full((1,), problem.dim, dtype=torch.long, device=device)

    fe_trace = [int(problem.evaluations)]
    best_trace = [float(problem.best_raw)]
    generation_best_trace = [float(fitness.min().item())]
    accepted_total = 0
    with (
        torch.inference_mode(),
        torch.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=device.type == "cuda",
        ),
    ):
        for _ in range(generations):
            aligned_x, aligned_y = align_history_to_current_fitness(
                torch.stack(history_x, dim=1),
                torch.stack(history_y, dim=1),
            )
            proposal = model(
                history_x=aligned_x,
                history_y=aligned_y,
                true_dim=true_dim,
            )
            candidate, candidate_y = adapter.evaluate(proposal["candidate_x"].float())
            population, fitness, accepted = one_to_one_greedy_selection(
                proposal["parent_x"],
                proposal["parent_y"],
                candidate,
                candidate_y,
            )
            accepted_total += int(accepted.sum().item())
            history_x = [*aligned_x.unbind(dim=1)[1:], population]
            history_y = [*aligned_y.unbind(dim=1)[1:], fitness]
            fe_trace.append(int(problem.evaluations))
            best_trace.append(float(problem.best_raw))
            generation_best_trace.append(float(fitness.min().item()))

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    expected_fes = A2M_CONTINUE_POPULATION_SIZE * (generations + 1)
    if problem.evaluations != expected_fes:
        raise RuntimeError(
            f"A2M_continue FE mismatch: observed={problem.evaluations}, expected={expected_fes}"
        )

    fe = np.asarray(fe_trace, dtype=np.int64)
    best_raw = np.asarray(best_trace, dtype=np.float64)
    generation_best_raw = np.asarray(generation_best_trace, dtype=np.float64)
    optimum = None if problem.optimum is None else float(problem.optimum)
    regret = (
        np.full(best_raw.shape, np.nan, dtype=np.float64) if optimum is None else best_raw - optimum
    )
    return A2MContinueRun(
        fes=int(problem.evaluations),
        generations=generations,
        elapsed_seconds=elapsed,
        fe=fe,
        best_raw=best_raw,
        regret=regret,
        generation_best_raw=generation_best_raw,
        optimum=optimum,
        initial_best_raw=float(generation_best_raw[0]),
        accepted_total=accepted_total,
        population_size=A2M_CONTINUE_POPULATION_SIZE,
        history_length=A2M_CONTINUE_HISTORY_LENGTH,
        checkpoint=runtime.checkpoint_name,
        checkpoint_format=getattr(runtime, "checkpoint_format", "unknown"),
        num_network_params=model.parameter_count,
        torch_device=str(device),
        inference_dtype="torch.float32",
        autocast_dtype="torch.bfloat16" if device.type == "cuda" else None,
    )


__all__ = [
    "A2MContinueRun",
    "A2M_CONTINUE_CHECKPOINT_FORMAT",
    "A2M_PRETRAIN_CHECKPOINT_FORMAT",
    "A2M_CONTINUE_HISTORY_LENGTH",
    "A2M_CONTINUE_POPULATION_SIZE",
    "_load_runtime_any",
    "run_a2m_continue",
]
