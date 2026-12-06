from __future__ import annotations

import argparse
import hashlib
import io
import json
import multiprocessing as mp
import os
import sys
import tarfile
import time
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from a2m.cli import parse_int_set
from a2m.data.gtde import GTDEConfig
from a2m.data.gtde_supervision import (
    generate_gtde_supervision_trajectory,
)
from a2m.data.mixed_variable import VARIABLE_MODES
from a2m.problems import (
    POM_TF_SUPERVISION_FORMAT,
    POMTFProblem,
    POMTFProblemRecord,
    build_problem_record,
    encode_pom_tf_supervision_npz,
    supervision_member_name,
)
from a2m.teachers.lion import (
    population_history_to_supervision,
    resample_population_history_by_fes,
    run_projected_lion,
)

SHARD_FORMAT = "pom_tf1-5_multi_teacher_problem_shard_r0_v1"
SUPPORTED_TEACHERS = ("gtde150", "gp_logei_ga", "projected_lion")
SUPPORTED_DIMENSIONS = (20, 50, 100, 200)
_ARGS: argparse.Namespace | None = None


@dataclass(frozen=True)
class ProblemKey:
    split: str
    dim: int
    function_id: int
    task_id: int


@dataclass(frozen=True)
class GenerationResult:
    problem_id: str
    teacher: str
    split: str
    dim: int
    function_id: int
    task_id: int
    status: str
    bytes_written: int
    elapsed_seconds: float
    error: str = ""


def _record(key: ProblemKey) -> POMTFProblemRecord:
    assert _ARGS is not None
    return build_problem_record(
        function_id=key.function_id,
        dim=key.dim,
        instance_id=key.task_id,
        split=key.split,
        base_seed=_ARGS.base_seed,
        teacher_n_gt=150 if _ARGS.teacher == "gtde150" else 0,
        population_size=100,
        population_states=100,
        variable_mode=_ARGS.variable_mode,
    )


def _teacher_seed(*, base_seed: int, problem_id: str, teacher: str) -> int:
    payload = f"POM-TF-TEACHER-R0-v1|{base_seed}|{problem_id}|{teacher}|0".encode()
    return int.from_bytes(hashlib.blake2s(payload, digest_size=8).digest(), "little")


def _shard_path(root: Path, record: POMTFProblemRecord) -> Path:
    return (
        root
        / record.split
        / f"d{record.dim}"
        / f"TF{record.function_id:02d}"
        / f"{record.problem_id}.tar"
    )


def _add_bytes(archive: tarfile.TarFile, *, name: str, payload: bytes) -> None:
    info = tarfile.TarInfo(name=name)
    info.size = len(payload)
    info.mtime = 0
    info.mode = 0o644
    archive.addfile(info, io.BytesIO(payload))


def _validate_existing(
    path: Path,
    *,
    record: POMTFProblemRecord,
    teacher: str,
) -> bool:
    if not path.is_file():
        return False
    try:
        with tarfile.open(path, mode="r") as archive:
            metadata_file = archive.extractfile("_meta.json")
            if metadata_file is None:
                return False
            metadata = json.loads(metadata_file.read().decode("utf-8"))
            members = [
                member.name for member in archive.getmembers() if member.name.endswith(".npz")
            ]
        return (
            metadata.get("format") == SHARD_FORMAT
            and metadata.get("trajectory_format") == POM_TF_SUPERVISION_FORMAT
            and metadata.get("teacher") == teacher
            and metadata.get("problem_id") == record.problem_id
            and metadata.get("problem_fingerprint_sha256") == record.fingerprint_sha256
            and metadata.get("task_id") == record.instance_id
            and metadata.get("repeat_ids") == [0]
            and members == [supervision_member_name(record, 0)]
        )
    except (OSError, tarfile.TarError, json.JSONDecodeError, TypeError):
        return False


def _generate_trajectory(
    *,
    teacher: str,
    problem: POMTFProblem,
    record: POMTFProblemRecord,
    seed: int,
) -> object:
    if teacher == "gtde150":
        return generate_gtde_supervision_trajectory(
            problem=problem,
            dim=record.dim,
            seed=seed,
            config=GTDEConfig(population_size=100, n_gt=150),
            population_states=100,
        )
    if teacher == "projected_lion":
        history, fes_by_state = run_projected_lion(
            problem=problem,
            seed=seed,
        )
        return population_history_to_supervision(
            history=history,
            lower=problem.lb,
            upper=problem.ub,
            fes_by_state=fes_by_state,
            algorithm_fes=int(fes_by_state[-1]),
        )
    if teacher == "gp_logei_ga":
        from a2m.teachers.gp_logei import GPLogEIGAEA

        optimizer = GPLogEIGAEA(
            dim=record.dim,
            lb=problem.lb,
            ub=problem.ub,
            pop_size=100,
            max_fes=10_000,
            seed=seed,
        )
        history, lower, upper = optimizer.optimize(
            problem.eval,
            verbose=False,
            store_history=True,
        )
        if optimizer.fes != 10_000:
            raise RuntimeError(f"GP-LogEI-GA produced states={len(history)} FEs={optimizer.fes}")
        target_fes = np.arange(100, 10_001, 100, dtype=np.int64)
        sampled_history = resample_population_history_by_fes(
            history=history,
            history_fes=optimizer.history_fes,
            target_fes=target_fes,
        )
        return population_history_to_supervision(
            history=sampled_history,
            lower=lower,
            upper=upper,
            fes_by_state=target_fes,
            algorithm_fes=optimizer.fes,
        )
    raise ValueError(f"unsupported teacher={teacher!r}")


def _generate_problem(key: ProblemKey) -> GenerationResult:
    assert _ARGS is not None
    started = time.perf_counter()
    teacher = str(_ARGS.teacher)
    record = _record(key)
    root = Path(_ARGS.out_root).expanduser().resolve() / teacher
    output = _shard_path(root, record)
    if not _ARGS.force and _validate_existing(
        output,
        record=record,
        teacher=teacher,
    ):
        return GenerationResult(
            record.problem_id,
            teacher,
            record.split,
            record.dim,
            record.function_id,
            record.instance_id,
            "skipped",
            output.stat().st_size,
            time.perf_counter() - started,
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.tmp-{os.getpid()}")
    seed = _teacher_seed(
        base_seed=_ARGS.base_seed,
        problem_id=record.problem_id,
        teacher=teacher,
    )
    try:
        problem = POMTFProblem(record)
        trajectory = _generate_trajectory(
            teacher=teacher,
            problem=problem,
            record=record,
            seed=seed,
        )
        payload = encode_pom_tf_supervision_npz(
            record=record,
            repeat_id=0,
            seed=seed,
            teacher_name=teacher,
            teacher_n_gt=150 if teacher == "gtde150" else 0,
            trajectory=trajectory,
        )
        metadata = {
            "format": SHARD_FORMAT,
            "trajectory_format": POM_TF_SUPERVISION_FORMAT,
            "teacher": teacher,
            "problem": record.to_dict(),
            "problem_id": record.problem_id,
            "problem_fingerprint_sha256": record.fingerprint_sha256,
            "task_id": record.instance_id,
            "legacy_instance_id": record.instance_id,
            "repeat_ids": [0],
            "population_states": 100,
            "population_size": 100,
            "teacher_n_gt": 150 if teacher == "gtde150" else 0,
            "base_seed": _ARGS.base_seed,
            "labels": [
                "population",
                "fitness",
                "teacher_delta",
                "crossover_mask",
                "selection_accepted",
            ],
            "variable_mode": record.variable_mode,
            "integer_step": record.integer_step,
            "integer_indices": list(record.integer_indices),
        }
        with tarfile.open(temporary, mode="w") as archive:
            _add_bytes(
                archive,
                name="_meta.json",
                payload=json.dumps(metadata, indent=2, sort_keys=True).encode(),
            )
            _add_bytes(
                archive,
                name=supervision_member_name(record, 0),
                payload=payload,
            )
        temporary.replace(output)
        return GenerationResult(
            record.problem_id,
            teacher,
            record.split,
            record.dim,
            record.function_id,
            record.instance_id,
            "done",
            output.stat().st_size,
            time.perf_counter() - started,
        )
    except Exception as exc:
        temporary.unlink(missing_ok=True)
        return GenerationResult(
            record.problem_id,
            teacher,
            record.split,
            record.dim,
            record.function_id,
            record.instance_id,
            "failed",
            0,
            time.perf_counter() - started,
            f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}",
        )


def _atomic_write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True))
    temporary.replace(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate one R0 teacher trajectory per randomized POM TF task."
    )
    parser.add_argument("--teacher", choices=SUPPORTED_TEACHERS, required=True)
    parser.add_argument("--out-root", required=True)
    parser.add_argument("--split", choices=("train", "val"), required=True)
    parser.add_argument("--task-ids", required=True)
    parser.add_argument("--dimensions", default="20,50,100,200")
    parser.add_argument("--functions", default="1-5")
    parser.add_argument("--base-seed", type=int, default=20260820)
    parser.add_argument(
        "--variable-mode",
        choices=VARIABLE_MODES,
        default="continuous",
        help="continuous preserves the original pipeline; mixed-integer enables MV-TF.",
    )
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--part-index", type=int, default=0)
    parser.add_argument("--num-parts", type=int, default=1)
    parser.add_argument("--max-problems", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--state-path", required=True)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    global _ARGS
    args = parse_args()
    dimensions = parse_int_set(args.dimensions)
    functions = parse_int_set(args.functions)
    task_ids = parse_int_set(args.task_ids)
    if dimensions != SUPPORTED_DIMENSIONS or functions != (1, 2, 3, 4, 5):
        raise ValueError("protocol requires TF1-TF5 and D20/D50/D100/D200")
    if args.workers < 1 or args.num_parts < 1:
        raise ValueError("workers and num-parts must be positive")
    if not 0 <= args.part_index < args.num_parts:
        raise ValueError("part-index must be in [0,num-parts)")
    all_keys = [
        ProblemKey(args.split, dim, function_id, task_id)
        for dim in dimensions
        for function_id in functions
        for task_id in task_ids
    ]
    selected = [
        key for index, key in enumerate(all_keys) if index % args.num_parts == args.part_index
    ]
    if args.max_problems > 0:
        selected = selected[: args.max_problems]
    if not selected:
        raise ValueError("generation partition selected no tasks")
    _ARGS = args
    state_path = Path(args.state_path).expanduser().resolve()
    started = time.perf_counter()
    counts = {"done": 0, "skipped": 0, "failed": 0}
    state: dict[str, object] = {
        "format": "pom_tf_multi_teacher_r0_generation_state_v1",
        "status": "running",
        "teacher": args.teacher,
        "split": args.split,
        "part_index": args.part_index,
        "num_parts": args.num_parts,
        "tasks_total": len(selected),
        "tasks_completed": 0,
        "dimensions": list(dimensions),
        "functions": list(functions),
        "task_ids": list(task_ids),
        "repeat_ids": [0],
        "variable_mode": args.variable_mode,
        "counts": counts,
        "started_unix": time.time(),
    }
    _atomic_write_json(state_path, state)
    context = mp.get_context("fork")
    with context.Pool(processes=args.workers) as pool:
        for index, result in enumerate(
            pool.imap_unordered(_generate_problem, selected, chunksize=1),
            start=1,
        ):
            counts[result.status] += 1
            if result.status == "failed":
                print(result.error, file=sys.stderr, flush=True)
            if index % args.log_every == 0 or index == len(selected) or result.status == "failed":
                elapsed = time.perf_counter() - started
                rate = index / max(elapsed, 1.0e-9)
                state.update(
                    {
                        "status": "running",
                        "tasks_completed": index,
                        "counts": dict(counts),
                        "elapsed_seconds": elapsed,
                        "eta_seconds": (len(selected) - index) / max(rate, 1.0e-9),
                        "last_result": asdict(result),
                    }
                )
                _atomic_write_json(state_path, state)
                print(
                    f"teacher={args.teacher} split={args.split} "
                    f"tasks={index}/{len(selected)} counts={counts} "
                    f"elapsed={elapsed:.1f}s eta={state['eta_seconds']:.1f}s",
                    flush=True,
                )
    state.update(
        {
            "status": "complete" if counts["failed"] == 0 else "failed",
            "tasks_completed": len(selected),
            "counts": dict(counts),
            "elapsed_seconds": time.perf_counter() - started,
            "eta_seconds": 0.0,
            "finished_unix": time.time(),
        }
    )
    _atomic_write_json(state_path, state)
    if counts["failed"]:
        raise RuntimeError(f"generation had {counts['failed']} failed tasks")


if __name__ == "__main__":
    main()
