from __future__ import annotations

import contextlib
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from a2m.policy.history_mutation import (
    align_history_to_current_fitness,
)
from a2m.surrogate.acquisition import (
    generate_rbf_mixup_augmentation,
    select_batch_indices,
)
from a2m.surrogate.finetune import finetune_from_initial, load_payload, predict

from .population import (
    A2M_CONTINUE_CHECKPOINT_FORMAT,
    _checkpoint_name,
)
from .population import (
    _load_runtime_any as _load_history_runtime,
)

A2M_EOP_BUDGET = 300
A2M_EOP_INITIAL_SIZE = 100
A2M_EOP_SELECTED_PER_ROUND = 5
A2M_EOP_ROUNDS = 40
A2M_EOP_HISTORY_LENGTH = 5
A2M_EOP_FINETUNE_STEPS = 50
A2M_EOP_RBF_AUGMENTATION_SIZE = 50
A2M_EOP_METHOD = (
    "history_pom_hybrid_masked_population_rollout1_select5_neural_pom_"
    "top3_diverse2_rbfaug50w0.1_random_mixup_pr0_pe0k5_two_blocks_fe300"
)

_X2Y_PAYLOAD_CACHE: dict[str, dict[str, object]] = {}


@dataclass(frozen=True)
class A2MEOPRun:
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
    selected_per_round: int
    real_batches: int
    method: str
    history_checkpoint: str
    history_checkpoint_format: str
    x2y_checkpoint: str
    history_network_params: int
    x2y_network_params: int
    x2y_trainable_params: int
    torch_device: str
    inference_dtype: str
    autocast_dtype: str | None
    finetune_seconds: float


def _load_x2y_payload(checkpoint: Any) -> dict[str, object]:
    key = str(checkpoint)
    cached = _X2Y_PAYLOAD_CACHE.get(key)
    if cached is None:
        cached = load_payload(checkpoint)
        _X2Y_PAYLOAD_CACHE[key] = cached
    return cached


def _resolve_device(requested_device: str) -> torch.device:
    device = torch.device(requested_device)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("A2M_eop supports only cpu and cuda devices")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"A2M_eop requested unavailable device: {requested_device}")
    return device


class _ProblemAdapter:
    def __init__(self, problem: Any, device: torch.device) -> None:
        self.problem = problem
        self.device = device
        lower = np.broadcast_to(np.asarray(problem.lb, dtype=np.float64), (problem.dim,)).copy()
        upper = np.broadcast_to(np.asarray(problem.ub, dtype=np.float64), (problem.dim,)).copy()
        if not np.isfinite(lower).all() or not np.isfinite(upper).all():
            raise ValueError("A2M_eop requires finite bounds")
        if np.any(lower >= upper):
            raise ValueError("A2M_eop requires lower bounds below upper bounds")
        self.lower_np = lower
        self.upper_np = upper
        self.lower = torch.as_tensor(lower, dtype=torch.float32, device=device)
        self.upper = torch.as_tensor(upper, dtype=torch.float32, device=device)

    def normalize(self, raw: np.ndarray | torch.Tensor) -> np.ndarray:
        values = raw.detach().cpu().numpy() if torch.is_tensor(raw) else np.asarray(raw)
        normalized = (
            2.0
            * (np.asarray(values, dtype=np.float64) - self.lower_np)
            / (self.upper_np - self.lower_np)
            - 1.0
        )
        return normalized.astype(np.float32)

    def denormalize(self, normalized: np.ndarray) -> np.ndarray:
        values = np.asarray(normalized, dtype=np.float64)
        raw = self.lower_np + 0.5 * (values + 1.0) * (self.upper_np - self.lower_np)
        return raw.astype(np.float32)

    def evaluate(
        self,
        raw: np.ndarray | torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, float]:
        values = torch.as_tensor(raw, dtype=torch.float32, device=self.device)
        if values.ndim != 2 or values.shape[1] != self.problem.dim:
            raise ValueError("A2M_eop evaluation input must have shape [N,D]")
        if not bool(torch.isfinite(values).all()):
            raise FloatingPointError("A2M_eop candidate contains NaN/Inf")
        repaired = torch.maximum(torch.minimum(values, self.upper), self.lower)
        fitness = torch.as_tensor(
            self.problem.eval(repaired), dtype=torch.float32, device=self.device
        ).reshape(-1)
        if fitness.shape != (values.shape[0],) or not bool(torch.isfinite(fitness).all()):
            raise FloatingPointError("A2M_eop objective returned invalid fitness")
        batch_best = float(self.problem.evaluation_trace[-1]["batch_best_raw"])
        return repaired, fitness, batch_best


def _initial_population(
    adapter: _ProblemAdapter,
    *,
    suite: str,
    seed: int,
) -> torch.Tensor:
    if suite == "bbob":
        unit = torch.rand(
            (A2M_EOP_INITIAL_SIZE, adapter.problem.dim),
            device=adapter.device,
            dtype=torch.float32,
        )
        return unit * (adapter.upper - adapter.lower) + adapter.lower
    if suite in {"cec2020", "cec2026"}:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed)
        unit = torch.rand(
            (A2M_EOP_INITIAL_SIZE, adapter.problem.dim),
            generator=generator,
            dtype=torch.float64,
        ).numpy()
        raw = adapter.lower_np + unit * (adapter.upper_np - adapter.lower_np)
        return torch.from_numpy(raw).to(device=adapter.device, dtype=torch.float32)
    raise ValueError(f"A2M_eop does not support suite {suite!r}")


def _stable_round_seed(
    *,
    dimension: int,
    function: int,
    repeat: int,
    observed_fe: int,
) -> int:
    return int(
        20260824 + dimension * 1_000_003 + function * 10_007 + repeat * 101 + observed_fe * 17
    )


def _point_key(point: np.ndarray) -> bytes:

    return np.ascontiguousarray(point, dtype=np.float32).tobytes()


@contextlib.contextmanager
def _preserve_torch_rng(device: torch.device):

    cpu_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    try:
        yield
    finally:
        torch.set_rng_state(cpu_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state(cuda_state, device)


def run_a2m_eop(
    *,
    problem: Any,
    x2y_checkpoint: Any,
    history_checkpoint: Any,
    seed: int,
    budget: int,
    generation_cap: int,
    requested_device: str,
    suite: str,
    function: int,
    repeat: int,
) -> A2MEOPRun:

    if budget != A2M_EOP_BUDGET:
        raise ValueError(f"A2M_eop is defined only for budget 300; received {budget}")
    if generation_cap < A2M_EOP_ROUNDS:
        raise ValueError("A2M_eop requires at least 40 generation slots for its FE300 loop")
    if problem.dim > 500:
        raise ValueError("A2M_eop X-to-Y checkpoint supports at most D500")
    device = _resolve_device(requested_device)
    history_runtime = _load_history_runtime(history_checkpoint, requested_device)
    if history_runtime.checkpoint_format != A2M_CONTINUE_CHECKPOINT_FORMAT:
        raise ValueError(
            "A2M_eop History-POM checkpoint format is invalid: "
            f"{history_runtime.checkpoint_format!r}"
        )
    history_model = history_runtime.model
    if history_model.config.population_size != A2M_EOP_INITIAL_SIZE:
        raise ValueError("A2M_eop History-POM checkpoint must use population 100")
    if history_model.config.history_length != A2M_EOP_HISTORY_LENGTH:
        raise ValueError("A2M_eop History-POM checkpoint must use K=5 history")
    payload = _load_x2y_payload(x2y_checkpoint)
    adapter = _ProblemAdapter(problem, device)

    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    problem.reset()
    started = time.perf_counter()
    initial = _initial_population(adapter, suite=suite, seed=seed)
    population, initial_fitness, initial_batch_best = adapter.evaluate(initial)
    archive_raw = population.detach().cpu().float().numpy()
    archive_x = adapter.normalize(population)
    archive_y = initial_fitness.detach().cpu().double().numpy()

    fe_trace = [int(problem.evaluations)]
    best_trace = [float(problem.best_raw)]
    generation_best_trace = [initial_batch_best]
    accepted_total = 0
    finetune_seconds = 0.0
    x2y_network_params = 0
    x2y_trainable_params = 0
    true_dim = torch.full((1,), problem.dim, dtype=torch.long, device=device)

    for _ in range(A2M_EOP_ROUNDS):
        observed_fe = int(problem.evaluations)
        round_seed = _stable_round_seed(
            dimension=problem.dim,
            function=function,
            repeat=repeat,
            observed_fe=observed_fe,
        )
        augmentation_x, augmentation_z = generate_rbf_mixup_augmentation(
            archive_x,
            archive_y,
            size=A2M_EOP_RBF_AUGMENTATION_SIZE,
            seed=round_seed + 3_000_017,
        )
        with _preserve_torch_rng(device):
            surrogate, adaptation = finetune_from_initial(
                payload=payload,
                archive_x=archive_x,
                archive_y=archive_y,
                augmentation_x=augmentation_x,
                augmentation_z=augmentation_z,
                device=device,
                seed=round_seed,
                steps=A2M_EOP_FINETUNE_STEPS,
            )
        finetune_seconds += float(adaptation["seconds"])
        x2y_network_params = int(adaptation["total_parameters"])
        x2y_trainable_params = int(adaptation["trainable_parameters"])

        best_indices = np.argsort(archive_y, kind="stable")[:A2M_EOP_INITIAL_SIZE]
        current_raw = archive_raw[best_indices]
        mean = float(archive_y.mean())
        std = max(float(archive_y.std(ddof=1)), 1.0e-8)
        proxy_y = ((archive_y[best_indices] - mean) / std).astype(np.float32)
        current_population = torch.from_numpy(current_raw).to(device=device, dtype=torch.float32)[
            None
        ]
        current_fitness = torch.from_numpy(proxy_y).to(device=device, dtype=torch.float32)[None]
        history_x = [current_population] * A2M_EOP_HISTORY_LENGTH
        history_y = [current_fitness] * A2M_EOP_HISTORY_LENGTH
        with (
            torch.inference_mode(),
            torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=device.type == "cuda",
            ),
        ):
            aligned_x, aligned_y = align_history_to_current_fitness(
                torch.stack(history_x, dim=1),
                torch.stack(history_y, dim=1),
            )
            proposal = history_model(
                history_x=aligned_x,
                history_y=aligned_y,
                true_dim=true_dim,
            )
        candidate_raw = proposal["candidate_x"][0].float().detach().cpu().numpy()
        candidate_x = adapter.normalize(candidate_raw)
        scores = predict(surrogate, candidate_x, device)
        if scores.shape != (A2M_EOP_INITIAL_SIZE,) or not np.isfinite(scores).all():
            raise FloatingPointError("A2M_eop X-to-Y predictor returned invalid scores")

        known = {_point_key(point) for point in archive_x}
        eligible: list[int] = []
        eligible_keys: set[bytes] = set()
        for index, point in enumerate(candidate_x):
            key = _point_key(point)
            if key in known or key in eligible_keys:
                continue
            eligible.append(index)
            eligible_keys.add(key)
        if len(eligible) < A2M_EOP_SELECTED_PER_ROUND:
            raise RuntimeError("A2M_eop produced fewer than five unique unevaluated candidates")
        chosen = select_batch_indices(
            eligible=np.asarray(eligible, dtype=np.int64),
            scores=scores,
            candidates=candidate_x,
            archive_x=archive_x,
        )
        selected_raw = adapter.denormalize(candidate_x[chosen])
        evaluated_raw, evaluated_fitness, batch_best = adapter.evaluate(selected_raw)
        new_raw = evaluated_raw.detach().cpu().float().numpy()
        new_x = adapter.normalize(evaluated_raw)
        new_y = evaluated_fitness.detach().cpu().double().numpy()
        old_size = archive_y.size
        archive_raw = np.concatenate((archive_raw, new_raw), axis=0)
        archive_x = np.concatenate((archive_x, new_x), axis=0)
        archive_y = np.concatenate((archive_y, new_y), axis=0)
        next_top = set(np.argsort(archive_y, kind="stable")[:A2M_EOP_INITIAL_SIZE].tolist())
        accepted_total += len(
            set(range(old_size, old_size + A2M_EOP_SELECTED_PER_ROUND)) & next_top
        )
        fe_trace.append(int(problem.evaluations))
        best_trace.append(float(problem.best_raw))
        generation_best_trace.append(batch_best)
        del surrogate

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    if problem.evaluations != A2M_EOP_BUDGET:
        raise RuntimeError(f"A2M_eop FE mismatch: observed={problem.evaluations}, expected=300")
    fe = np.asarray(fe_trace, dtype=np.int64)
    expected_fe = np.arange(100, 301, 5, dtype=np.int64)
    if not np.array_equal(fe, expected_fe):
        raise RuntimeError("A2M_eop FE checkpoints differ from 100,105,...,300")
    best_raw = np.asarray(best_trace, dtype=np.float64)
    generation_best_raw = np.asarray(generation_best_trace, dtype=np.float64)
    optimum = None if problem.optimum is None else float(problem.optimum)
    regret = (
        np.full(best_raw.shape, np.nan, dtype=np.float64) if optimum is None else best_raw - optimum
    )
    return A2MEOPRun(
        fes=int(problem.evaluations),
        generations=A2M_EOP_ROUNDS,
        elapsed_seconds=elapsed,
        fe=fe,
        best_raw=best_raw,
        regret=regret,
        generation_best_raw=generation_best_raw,
        optimum=optimum,
        initial_best_raw=float(generation_best_raw[0]),
        accepted_total=accepted_total,
        population_size=A2M_EOP_INITIAL_SIZE,
        history_length=A2M_EOP_HISTORY_LENGTH,
        selected_per_round=A2M_EOP_SELECTED_PER_ROUND,
        real_batches=A2M_EOP_ROUNDS,
        method=A2M_EOP_METHOD,
        history_checkpoint=history_runtime.checkpoint_name,
        history_checkpoint_format=history_runtime.checkpoint_format,
        x2y_checkpoint=_checkpoint_name(x2y_checkpoint),
        history_network_params=history_model.parameter_count,
        x2y_network_params=x2y_network_params,
        x2y_trainable_params=x2y_trainable_params,
        torch_device=str(device),
        inference_dtype="torch.float32",
        autocast_dtype="torch.bfloat16" if device.type == "cuda" else None,
        finetune_seconds=finetune_seconds,
    )


__all__ = [
    "A2MEOPRun",
    "A2M_EOP_BUDGET",
    "A2M_EOP_METHOD",
    "run_a2m_eop",
]
