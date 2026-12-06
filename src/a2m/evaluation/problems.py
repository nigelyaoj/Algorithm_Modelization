from __future__ import annotations

import importlib
import time
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import torch

from .benchmarks.bbob import DIMENSIONS as BBOB_DIMS
from .benchmarks.bbob import make_objective as make_bbob_objective
from .benchmarks.eopccv import create_eopccv_problem
from .benchmarks.mvbbob import make_objective as make_mvbbob_objective
from .config import ExperimentConfig

CEC2020_FOPT = {
    1: 100.0,
    2: 1100.0,
    3: 700.0,
    4: 1900.0,
    5: 1700.0,
    6: 1600.0,
    7: 2100.0,
    8: 2200.0,
    9: 2400.0,
    10: 2500.0,
}
CEC2008_FOPT = {1: -450.0, 2: -450.0, 3: 390.0, 4: -330.0, 5: -180.0, 6: -140.0}


@dataclass(frozen=True)
class SuiteSpec:
    name: str
    function_ids: frozenset[int]
    dimensions: frozenset[int]
    uses_instances: bool
    note: str = ""
    function_dimensions: tuple[tuple[frozenset[int], frozenset[int]], ...] = ()

    def supports_dimension(self, function: int, dimension: int) -> bool:
        for functions, dimensions in self.function_dimensions:
            if function in functions:
                return dimension in dimensions
        return dimension in self.dimensions


SUITES: dict[str, SuiteSpec] = {
    "bbob": SuiteSpec(
        "bbob",
        frozenset(range(1, 25)),
        BBOB_DIMS,
        False,
        "POM PyTorch BBOB with one frozen offset landscape per dimension.",
    ),
    "mvbbob": SuiteSpec(
        "mvbbob",
        frozenset(range(1, 25)),
        BBOB_DIMS,
        False,
        "DEMV mixed-variable transform over POM BBOB frozen landscapes.",
    ),
    "eopccv": SuiteSpec(
        "eopccv",
        frozenset(range(1, 31)),
        frozenset({10}),
        False,
        "PlatEMO expensive continuous/categorical benchmark; fixed at D10.",
    ),
    "cec2020": SuiteSpec("cec2020", frozenset(range(1, 11)), frozenset({10, 20}), False),
    "cec2026": SuiteSpec(
        "cec2026",
        frozenset(range(1, 30)),
        frozenset({30}),
        False,
        "CEC2026 bound-constrained SOP: CEC2017 F1/F3-F30 at D30, with public labels F1-F29.",
    ),
}


class BudgetedProblem:
    def __init__(
        self,
        *,
        name: str,
        dimension: int,
        lower: float | np.ndarray,
        upper: float | np.ndarray,
        objective: Callable[[np.ndarray], np.ndarray],
        budget: int,
        optimum: float | None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.name = name
        self.dim = int(dimension)
        lower_array = np.asarray(lower, dtype=np.float64)
        upper_array = np.asarray(upper, dtype=np.float64)

        self.lb = (
            float(lower_array.reshape(-1)[0])
            if np.all(lower_array == lower_array.reshape(-1)[0])
            else lower_array
        )
        self.ub = (
            float(upper_array.reshape(-1)[0])
            if np.all(upper_array == upper_array.reshape(-1)[0])
            else upper_array
        )
        self.objective = objective
        self.differentiable_objective = getattr(objective, "torch_objective", None)
        self.budget = int(budget)
        self.optimum = optimum
        self.metadata = metadata or {}
        self.reset()

    def __str__(self) -> str:
        return self.name

    def reset(self) -> None:
        self.T1 = 0.0
        self.evaluations = 0
        self.best_raw = float("inf")
        self.best_x: np.ndarray | None = None
        self.fitness_trace: list[float] = []
        self.evaluation_trace: list[dict[str, float | int]] = []

    def eval(self, x: Any):
        tensor_input = torch.is_tensor(x)
        tensor_device = x.device if tensor_input else None
        tensor_dtype = x.dtype if tensor_input and x.is_floating_point() else torch.float64
        source = x.detach().cpu().numpy() if tensor_input else np.asarray(x)
        source = np.asarray(source, dtype=np.float64)
        scalar = source.ndim == 1
        rows = source.reshape(1, -1) if scalar else source.reshape(-1, source.shape[-1])
        if rows.shape[1] != self.dim:
            raise ValueError(f"{self.name}: expected dimension {self.dim}, got {rows.shape[1]}")
        evaluated_count = len(rows)
        values = np.empty(evaluated_count, dtype=np.float64)
        if evaluated_count:
            fe_start = self.evaluations
            start = time.perf_counter()
            evaluated = np.asarray(self.objective(rows), dtype=np.float64).reshape(-1)
            elapsed_ms = (time.perf_counter() - start) * 1000
            if len(evaluated) != evaluated_count:
                raise ValueError(
                    f"{self.name}: objective returned {len(evaluated)} values "
                    f"for {evaluated_count} points"
                )
            if not np.all(np.isfinite(evaluated)):
                raise FloatingPointError(f"{self.name}: objective returned NaN/Inf")
            values[:] = evaluated
            self._record_evaluation(rows, evaluated, fe_start, elapsed_ms)
        result = np.float64(values[0]) if scalar else values.reshape(source.shape[:-1])
        if tensor_input:
            return torch.as_tensor(result, dtype=tensor_dtype, device=tensor_device)
        return result

    def eval_differentiable(self, x: torch.Tensor) -> torch.Tensor:

        if self.differentiable_objective is None:
            raise RuntimeError(
                f"{self.name} has no differentiable torch objective required by SSFT"
            )
        if not torch.is_tensor(x) or not x.is_floating_point():
            raise TypeError("eval_differentiable requires a floating torch.Tensor")
        scalar = x.ndim == 1
        rows = x.reshape(1, -1) if scalar else x.reshape(-1, x.shape[-1])
        if rows.shape[1] != self.dim:
            raise ValueError(f"{self.name}: expected dimension {self.dim}, got {rows.shape[1]}")
        fe_start = self.evaluations
        start = time.perf_counter()
        evaluated = self.differentiable_objective(rows).reshape(-1)
        elapsed_ms = (time.perf_counter() - start) * 1000
        if evaluated.shape != (len(rows),):
            raise ValueError(
                f"{self.name}: differentiable objective returned {tuple(evaluated.shape)}; "
                f"expected ({len(rows)},)"
            )
        detached = evaluated.detach().cpu().numpy().astype(np.float64, copy=False)
        if not np.all(np.isfinite(detached)):
            raise FloatingPointError(f"{self.name}: objective returned NaN/Inf")
        self._record_evaluation(
            rows.detach().cpu().numpy().astype(np.float64, copy=False),
            detached,
            fe_start,
            elapsed_ms,
        )
        shaped = evaluated[0] if scalar else evaluated.reshape(x.shape[:-1])
        return shaped

    def _record_evaluation(
        self,
        rows: np.ndarray,
        evaluated: np.ndarray,
        fe_start: int,
        elapsed_ms: float,
    ) -> None:
        self.T1 += elapsed_ms
        self.evaluations += len(rows)
        if self.budget == 300:
            self.fitness_trace.extend(float(value) for value in evaluated)
        best = int(np.argmin(evaluated))
        if evaluated[best] < self.best_raw:
            self.best_raw = float(evaluated[best])
            self.best_x = rows[best].copy()
        self.evaluation_trace.append(
            {
                "evaluation_batch": len(self.evaluation_trace),
                "fe_start": fe_start,
                "fe_end": self.evaluations,
                "batch_size": len(rows),
                "batch_best_raw": float(evaluated[best]),
                "best_so_far_raw": self.best_raw,
            }
        )

    def func(self, x: Any):

        return self.eval(x)


def make_bbob(config: ExperimentConfig, function: int, dimension: int):
    objective, source_metadata = make_bbob_objective(function, dimension, config.device)
    return BudgetedProblem(
        name=f"BBOB_F{function}_D{dimension}",
        dimension=dimension,
        lower=-10.0,
        upper=10.0,
        objective=objective,
        budget=config.budget,
        optimum=0.0,
        metadata={
            "suite": "bbob",
            "function": function,
            "instance": None,
            **source_metadata,
        },
    )


def make_mvbbob(config: ExperimentConfig, function: int, dimension: int):
    objective, source_metadata = make_mvbbob_objective(function, dimension, config.device)
    return BudgetedProblem(
        name=f"MVBBOB_F{function}_D{dimension}",
        dimension=dimension,
        lower=-10.0,
        upper=10.0,
        objective=objective,
        budget=config.budget,
        optimum=None,
        metadata={
            "suite": "mvbbob",
            "function": function,
            "instance": None,
            **source_metadata,
        },
    )


def make_eopccv(config: ExperimentConfig, function: int, dimension: int):
    source = create_eopccv_problem(function, dimension)

    def objective(rows: np.ndarray) -> np.ndarray:

        return np.asarray(source.evaluate(rows), dtype=np.float64)

    labels = tuple(int(value) for value in source.len_c)
    return BudgetedProblem(
        name=f"EOPCCV_F{function}_D{dimension}",
        dimension=dimension,
        lower=source.lb,
        upper=source.ub,
        objective=objective,
        budget=config.budget,
        optimum=0.0,
        metadata={
            "suite": "eopccv",
            "function": function,
            "instance": None,
            "implementation": source.__class__.__module__,
            "objective_family": source.objective_name,
            "continuous_dimension": int(source.Dr),
            "categorical_dimension": int(source.Dc),
            "continuous_indices": tuple(int(i) for i in source.continuous_indices),
            "categorical_indices": tuple(int(i) for i in source.categorical_indices),
            "categorical_cardinalities": labels,
            "categorical_encoding": "one_based_labels",
            "categorical_repair": "clip_then_matlab_round",
            "optimum_point": source.opt.copy(),
            "reference": ("Liu et al., IEEE Transactions on Cybernetics 52(11), 11348-11361, 2022"),
        },
    )


def make_cec(config: ExperimentConfig, suite: str, function: int, dimension: int):
    module = importlib.import_module(f".benchmarks.{suite}", package=__package__)
    if suite == "cec2013":
        source = getattr(module, f"F{function}")()
        actual_dim = int(source.dim)
        if dimension != actual_dim:
            raise ValueError(f"CEC2013 F{function} requires D={actual_dim}; got D={dimension}.")
        optimum = 0.0
    else:
        factory = getattr(module, f"create_{suite}_problem")
        source = factory(function, dimension)
        actual_dim = int(getattr(source, "dim", getattr(source, "nx", dimension)))
        optimum = CEC2008_FOPT.get(function) if suite == "cec2008" else None
        if suite == "cec2020":
            optimum = CEC2020_FOPT[function]
        elif suite == "cec2026":
            optimum = float(source.optimum)

    def objective(rows: np.ndarray) -> np.ndarray:

        values = source.func(rows)
        if hasattr(values, "detach"):
            values = values.detach().cpu().numpy()
        return np.asarray(values, dtype=np.float64)

    return BudgetedProblem(
        name=f"{suite.upper()}_F{function}_D{actual_dim}",
        dimension=actual_dim,
        lower=source.lb,
        upper=source.ub,
        objective=objective,
        budget=config.budget,
        optimum=optimum,
        metadata={
            "suite": suite,
            "function": function,
            "instance": None,
            "implementation": source.__class__.__module__,
            **({"source_function": int(source.source_func_num)} if suite == "cec2026" else {}),
        },
    )


def make_problem(
    config: ExperimentConfig,
    suite: str,
    function: int,
    instance: int | None,
    dimension: int,
):
    if suite == "bbob":
        if instance is not None:
            raise ValueError("BBOB has no instance axis")
        return make_bbob(config, function, dimension)
    if suite == "mvbbob":
        if instance is not None:
            raise ValueError("MVBBOB has no instance axis")
        return make_mvbbob(config, function, dimension)
    if suite == "eopccv":
        if instance is not None:
            raise ValueError("EOPCCV has no instance axis")
        return make_eopccv(config, function, dimension)
    return make_cec(config, suite, function, dimension)
