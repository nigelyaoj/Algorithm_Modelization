from __future__ import annotations

import io

import numpy as np

from a2m.data.gtde_supervision import GTDESupervisionTrajectory

from .problems import POMTFProblem, POMTFProblemRecord

POM_TF_SUPERVISION_FORMAT = "pom_tf1-5_multi_teacher_supervision_r0_v1"


def supervision_member_name(record: POMTFProblemRecord, repeat_id: int) -> str:
    return f"F{record.function_id}_I{record.instance_id}_R{int(repeat_id)}_dim{record.dim}.npz"


def encode_pom_tf_supervision_npz(
    *,
    record: POMTFProblemRecord,
    repeat_id: int,
    seed: int,
    teacher_name: str,
    teacher_n_gt: int,
    trajectory: GTDESupervisionTrajectory,
) -> bytes:
    populations = trajectory.normalized_populations
    states, population_size, dim = populations.shape
    transitions = states - 1
    expected_rows = (transitions, population_size)
    expected_coordinates = (*expected_rows, dim)
    if (population_size, dim) != (100, record.dim):
        raise ValueError("supervision population shape differs from record")
    if teacher_name not in {"gtde150", "gp_logei_ga", "projected_lion"}:
        raise ValueError(f"unsupported teacher_name={teacher_name!r}")
    for name, array, expected in (
        ("fitnesses", trajectory.fitnesses, (states, population_size)),
        ("teacher_delta", trajectory.teacher_deltas, expected_coordinates),
        ("crossover_mask", trajectory.crossover_masks, expected_coordinates),
        ("bound_repair_mask", trajectory.bound_repair_masks, expected_coordinates),
        ("candidate_fitness", trajectory.candidate_fitnesses, expected_rows),
        ("selection_accepted", trajectory.selection_accepted, expected_rows),
    ):
        if array.shape != expected:
            raise ValueError(f"{name} shape={array.shape}, expected={expected}")
    for name, array in (
        ("populations", populations),
        ("fitnesses", trajectory.fitnesses),
        ("teacher_delta", trajectory.teacher_deltas),
        ("candidate_fitness", trajectory.candidate_fitnesses),
    ):
        if not np.isfinite(array).all():
            raise FloatingPointError(f"{record.problem_id} {name} is non-finite")

    encoded_populations = np.empty_like(populations, dtype=np.float16)
    encoded_populations[0] = populations[0].astype(np.float16)
    encoded_populations[1:] = np.diff(populations.astype(np.float32), axis=0).astype(np.float16)
    problem = POMTFProblem(record)
    payload = io.BytesIO()
    np.savez_compressed(
        payload,
        format=np.asarray(POM_TF_SUPERVISION_FORMAT),
        population_encoding=np.asarray("initial_then_delta_float16"),
        populations_diff=encoded_populations,
        fitnesses=trajectory.fitnesses.astype(np.float32),
        moved=trajectory.moved.astype(np.bool_),
        fes_by_state=trajectory.fes_by_state.astype(np.int64),
        teacher_delta=trajectory.teacher_deltas.astype(np.float16),
        crossover_mask=trajectory.crossover_masks.astype(np.bool_),
        bound_repair_mask=trajectory.bound_repair_masks.astype(np.bool_),
        candidate_fitness=trajectory.candidate_fitnesses.astype(np.float32),
        selection_accepted=trajectory.selection_accepted.astype(np.bool_),
        best_index=trajectory.best_indices.astype(np.int16),
        f_value=trajectory.f_values.astype(np.float16),
        cr_value=trajectory.cr_values.astype(np.float16),
        r1_index=trajectory.r1_indices.astype(np.int16),
        r2_index=trajectory.r2_indices.astype(np.int16),
        label_kind=trajectory.label_kinds.astype(np.uint8),
        lb=np.full(dim, -1.0, dtype=np.float32),
        ub=np.full(dim, 1.0, dtype=np.float32),
        actual_lb=np.full(dim, record.lower_bound, dtype=np.float32),
        actual_ub=np.full(dim, record.upper_bound, dtype=np.float32),
        omega=record.omega_array.astype(np.float64),
        optimum_x=problem.optimum_x.astype(np.float64),
        n_generations=np.asarray(transitions, dtype=np.int64),
        n_pop=np.asarray(population_size, dtype=np.int64),
        n_dim=np.asarray(dim, dtype=np.int64),
        algorithm=np.asarray(teacher_name),
        teacher_name=np.asarray(teacher_name),
        problem_family=np.asarray(
            "mv_tf1-5" if record.variable_mode == "mixed-integer" else "pom_tf1-5"
        ),
        problem_id=np.asarray(record.problem_id),
        source_name=np.asarray(record.source_name),
        function_id=np.asarray(record.function_id, dtype=np.int64),
        structure_id=np.asarray(record.structure_id, dtype=np.int64),
        instance_id=np.asarray(record.instance_id, dtype=np.int64),
        task_id=np.asarray(record.instance_id, dtype=np.int64),
        repeat_id=np.asarray(int(repeat_id), dtype=np.int64),
        task_seed=np.asarray(record.task_seed, dtype=np.uint64),
        seed=np.asarray(int(seed), dtype=np.uint64),
        split=np.asarray(record.split),
        kind=np.asarray(record.kind),
        variable_mode=np.asarray(record.variable_mode),
        integer_step=np.asarray(record.integer_step, dtype=np.float64),
        integer_indices=np.asarray(record.integer_indices, dtype=np.int64),
        source_max_fes=np.asarray(record.source_max_fes, dtype=np.int64),
        evaluation_max_fes=np.asarray(record.evaluation_max_fes, dtype=np.int64),
        teacher_n_gt=np.asarray(int(teacher_n_gt), dtype=np.int64),
        teacher_algorithm_fes=np.asarray(trajectory.algorithm_fes, dtype=np.int64),
        actual_objective_rows=np.asarray(trajectory.actual_objective_rows, dtype=np.int64),
        problem_fingerprint_sha256=np.asarray(record.fingerprint_sha256),
    )
    return payload.getvalue()


__all__ = [
    "POM_TF_SUPERVISION_FORMAT",
    "encode_pom_tf_supervision_npz",
    "supervision_member_name",
]
