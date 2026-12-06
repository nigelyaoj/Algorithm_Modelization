from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass

import numpy as np

from a2m.data.mixed_variable import (
    CONTINUOUS_MODE,
    MIXED_INTEGER_MODE,
    MIXED_VARIABLE_PROTOCOL_VERSION,
    integer_indices,
    round_mixed_numpy,
    validate_variable_mode,
)

FORMULA_VERSION = "pom_training_functions_table3_reconstruction_v1"


@dataclass(frozen=True)
class POMTrainingFunctionSpec:
    function_id: int
    name: str
    lower: float
    upper: float
    omega_lower: float
    omega_upper: float


POM_TF_SPECS: dict[int, POMTrainingFunctionSpec] = {
    1: POMTrainingFunctionSpec(1, "shifted_l1", -10.0, 10.0, -10.0, 10.0),
    2: POMTrainingFunctionSpec(2, "shifted_coupled_l1", -10.0, 10.0, -10.0, 10.0),
    3: POMTrainingFunctionSpec(3, "shifted_sphere", -100.0, 100.0, -50.0, 50.0),
    4: POMTrainingFunctionSpec(4, "shifted_linf", -100.0, 100.0, -50.0, 50.0),
    5: POMTrainingFunctionSpec(5, "shifted_rosenbrock", -100.0, 100.0, -50.0, 50.0),
}


def _stable_uint64(namespace: str, *parts: object) -> int:
    payload = "|".join((namespace, *(str(part) for part in parts))).encode("utf-8")
    return int.from_bytes(hashlib.blake2s(payload, digest_size=8).digest(), "little")


def stable_task_seed(
    *,
    base_seed: int,
    split: str,
    dim: int,
    function_id: int,
    instance_id: int,
) -> int:
    return _stable_uint64(
        "POM-TF-TASK-v1",
        int(base_seed),
        split,
        int(dim),
        int(function_id),
        int(instance_id),
    )


def stable_repeat_seed(*, base_seed: int, problem_id: str, repeat_id: int) -> int:
    return _stable_uint64(
        "POM-TF-GTDE-v1",
        int(base_seed),
        problem_id,
        int(repeat_id),
    )


def sample_omega(*, spec: POMTrainingFunctionSpec, dim: int, seed: int) -> np.ndarray:
    if dim < 2:
        raise ValueError("POM TF1--TF5 data requires dim >= 2")
    rng = np.random.default_rng(int(seed))
    return rng.uniform(spec.omega_lower, spec.omega_upper, size=dim).astype(np.float64)


def evaluate_pom_training_function(
    rows: np.ndarray,
    *,
    function_id: int,
    omega: np.ndarray,
) -> np.ndarray:
    values = np.asarray(rows, dtype=np.float64)
    squeeze = values.ndim == 1
    if squeeze:
        values = values[None, :]
    if values.ndim != 2:
        raise ValueError(f"rows must be one- or two-dimensional, got {values.shape}")
    offset = np.asarray(omega, dtype=np.float64).reshape(-1)
    if values.shape[1] != offset.shape[0]:
        raise ValueError(f"row dim={values.shape[1]} differs from omega dim={offset.shape[0]}")
    z = values - offset[None, :]
    if function_id == 1:
        result = np.abs(z).sum(axis=-1)
    elif function_id == 2:
        result = np.abs(z[:, :-1] + z[:, 1:]).sum(axis=-1)
        result = result + np.abs(z).sum(axis=-1)
    elif function_id == 3:
        result = np.square(z).sum(axis=-1)
    elif function_id == 4:
        result = np.abs(z).max(axis=-1)
    elif function_id == 5:
        result = (
            100.0 * np.square(np.square(z[:, :-1]) - z[:, 1:]) + np.square(z[:, :-1] - 1.0)
        ).sum(axis=-1)
    else:
        raise ValueError(f"unknown POM training function TF{function_id}")
    if not np.isfinite(result).all():
        raise FloatingPointError(f"POM TF{function_id} produced non-finite fitness")
    return result[0] if squeeze else result


@dataclass(frozen=True)
class POMTFProblemRecord:
    problem_id: str
    source_name: str
    function_id: int
    structure_id: int
    instance_id: int
    kind: str
    dim: int
    lower_bound: float
    upper_bound: float
    omega_lower: float
    omega_upper: float
    task_seed: int
    omega: tuple[float, ...]
    source_max_fes: int
    evaluation_max_fes: int
    official_split: str
    split: str
    fingerprint_sha256: str
    variable_mode: str = CONTINUOUS_MODE
    integer_step: float = 1.0
    integer_indices: tuple[int, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    @property
    def omega_array(self) -> np.ndarray:
        return np.asarray(self.omega, dtype=np.float64)


def _problem_fingerprint(
    *,
    spec: POMTrainingFunctionSpec,
    dim: int,
    instance_id: int,
    split: str,
    task_seed: int,
    omega: np.ndarray,
    variable_mode: str,
    integer_step: float,
    integer_indices_: tuple[int, ...],
) -> str:
    digest = hashlib.sha256()
    digest.update(FORMULA_VERSION.encode("utf-8"))
    digest.update(
        (
            f"|TF{spec.function_id}|{spec.name}|D{dim}|I{instance_id}|{split}"
            f"|seed={task_seed}|bounds={spec.lower.hex()},{spec.upper.hex()}"
            f"|omega_bounds={spec.omega_lower.hex()},{spec.omega_upper.hex()}|"
        ).encode("utf-8")
    )
    digest.update(np.ascontiguousarray(omega, dtype="<f8").tobytes())
    if variable_mode != CONTINUOUS_MODE:
        digest.update(
            (
                f"|{MIXED_VARIABLE_PROTOCOL_VERSION}|mode={variable_mode}"
                f"|step={float(integer_step).hex()}|indices={','.join(map(str, integer_indices_))}"
            ).encode("utf-8")
        )
    return digest.hexdigest()


def build_problem_record(
    *,
    function_id: int,
    dim: int,
    instance_id: int,
    split: str,
    base_seed: int,
    teacher_n_gt: int,
    population_size: int,
    population_states: int,
    variable_mode: str = CONTINUOUS_MODE,
    integer_step: float = 1.0,
) -> POMTFProblemRecord:
    try:
        spec = POM_TF_SPECS[int(function_id)]
    except KeyError as exc:
        raise ValueError(f"function_id must be in {tuple(POM_TF_SPECS)}") from exc
    if instance_id < 0:
        raise ValueError("instance_id must be non-negative")
    variable_mode = validate_variable_mode(variable_mode)
    if integer_step <= 0.0 or not np.isfinite(integer_step):
        raise ValueError("integer_step must be finite and positive")
    mixed_indices = integer_indices(dim, function_id) if variable_mode == MIXED_INTEGER_MODE else ()
    task_seed = stable_task_seed(
        base_seed=base_seed,
        split=split,
        dim=dim,
        function_id=function_id,
        instance_id=instance_id,
    )
    omega = sample_omega(spec=spec, dim=dim, seed=task_seed)
    fingerprint = _problem_fingerprint(
        spec=spec,
        dim=dim,
        instance_id=instance_id,
        split=split,
        task_seed=task_seed,
        omega=omega,
        variable_mode=variable_mode,
        integer_step=integer_step,
        integer_indices_=mixed_indices,
    )
    family_prefix = "MVTF" if variable_mode == MIXED_INTEGER_MODE else "POMTF"
    problem_id = f"{family_prefix}_F{function_id:02d}_I{instance_id:03d}_D{dim:03d}"
    algorithm_fes = population_size + (population_states - 1) * (teacher_n_gt + population_size - 1)
    return POMTFProblemRecord(
        problem_id=problem_id,
        source_name=(
            f"MV-TF{function_id}-{spec.name}"
            if variable_mode == MIXED_INTEGER_MODE
            else f"POM-TF{function_id}-{spec.name}"
        ),
        function_id=function_id,
        structure_id=function_id,
        instance_id=instance_id,
        kind=(
            "mixed_integer_pom_training_function"
            if variable_mode == MIXED_INTEGER_MODE
            else "pom_training_function"
        ),
        dim=dim,
        lower_bound=spec.lower,
        upper_bound=spec.upper,
        omega_lower=spec.omega_lower,
        omega_upper=spec.omega_upper,
        task_seed=task_seed,
        omega=tuple(float(value) for value in omega),
        source_max_fes=algorithm_fes,
        evaluation_max_fes=10_000,
        official_split=split,
        split=split,
        fingerprint_sha256=fingerprint,
        variable_mode=variable_mode,
        integer_step=float(integer_step),
        integer_indices=mixed_indices,
    )


class POMTFProblem:
    def __init__(self, record: POMTFProblemRecord) -> None:
        self.record = record
        self.lb = np.full(record.dim, record.lower_bound, dtype=np.float64)
        self.ub = np.full(record.dim, record.upper_bound, dtype=np.float64)
        self._omega = record.omega_array

    def reset(self) -> None:
        return None

    def eval(self, rows: np.ndarray) -> np.ndarray:
        values = np.asarray(rows, dtype=np.float64)
        if self.record.variable_mode == MIXED_INTEGER_MODE:
            values = round_mixed_numpy(
                values,
                function_id=self.record.function_id,
                step=self.record.integer_step,
            )
        return evaluate_pom_training_function(
            values,
            function_id=self.record.function_id,
            omega=self._omega,
        )

    @property
    def optimum_x(self) -> np.ndarray:
        optimum = self._omega.copy()
        if self.record.function_id == 5:
            optimum += 1.0
        return optimum


__all__ = [
    "FORMULA_VERSION",
    "POM_TF_SPECS",
    "POMTFProblem",
    "POMTFProblemRecord",
    "POMTrainingFunctionSpec",
    "build_problem_record",
    "evaluate_pom_training_function",
    "sample_omega",
    "stable_repeat_seed",
    "stable_task_seed",
]
