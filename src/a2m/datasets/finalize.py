from __future__ import annotations

import argparse
import io
import json
import multiprocessing as mp
import tarfile
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from a2m.cli import parse_int_set
from a2m.data.mixed_variable import (
    MIXED_INTEGER_MODE,
    VARIABLE_MODES,
)
from a2m.datasets.generate import (
    SHARD_FORMAT,
    SUPPORTED_DIMENSIONS,
    SUPPORTED_TEACHERS,
)
from a2m.history.manifest import make_manifest, write_manifest
from a2m.history.trajectory import TrajectoryRun
from a2m.io import sha256_file
from a2m.problems import (
    POM_TF_SUPERVISION_FORMAT,
    POMTFProblem,
    build_problem_record,
    supervision_member_name,
)

REQUIRED_ARRAYS = {
    "format",
    "population_encoding",
    "populations_diff",
    "fitnesses",
    "moved",
    "fes_by_state",
    "teacher_delta",
    "crossover_mask",
    "bound_repair_mask",
    "candidate_fitness",
    "selection_accepted",
    "best_index",
    "f_value",
    "cr_value",
    "r1_index",
    "r2_index",
    "label_kind",
    "omega",
    "optimum_x",
    "n_generations",
    "n_pop",
    "n_dim",
    "algorithm",
    "teacher_name",
    "problem_family",
    "problem_id",
    "function_id",
    "instance_id",
    "task_id",
    "repeat_id",
    "task_seed",
    "seed",
    "split",
    "teacher_n_gt",
    "teacher_algorithm_fes",
    "actual_objective_rows",
    "problem_fingerprint_sha256",
}


@dataclass(frozen=True)
class AuditJob:
    path: str
    root: str
    teacher: str
    record: object


def _read_scalar(raw: np.lib.npyio.NpzFile, name: str) -> object:
    return np.asarray(raw[name]).item()


def _audit_member(
    payload: bytes,
    *,
    record: object,
    teacher: str,
) -> dict[str, object]:
    dim = int(record.dim)
    with np.load(io.BytesIO(payload), allow_pickle=False) as raw:
        missing = REQUIRED_ARRAYS.difference(raw.files)
        if missing:
            raise ValueError(f"{record.problem_id}/{teacher} missing {sorted(missing)}")
        expected_shapes = {
            "populations_diff": (100, 100, dim),
            "fitnesses": (100, 100),
            "moved": (99, 100),
            "fes_by_state": (100,),
            "teacher_delta": (99, 100, dim),
            "crossover_mask": (99, 100, dim),
            "bound_repair_mask": (99, 100, dim),
            "candidate_fitness": (99, 100),
            "selection_accepted": (99, 100),
            "best_index": (99,),
            "f_value": (99, 100),
            "cr_value": (99, 100),
            "r1_index": (99, 100),
            "r2_index": (99, 100),
            "label_kind": (99, 100),
            "omega": (dim,),
            "optimum_x": (dim,),
        }
        for name, shape in expected_shapes.items():
            if np.asarray(raw[name]).shape != shape:
                raise ValueError(
                    f"{record.problem_id}/{teacher} {name} "
                    f"shape={np.asarray(raw[name]).shape}, expected={shape}"
                )
        for name in (
            "populations_diff",
            "fitnesses",
            "teacher_delta",
            "candidate_fitness",
            "omega",
            "optimum_x",
        ):
            if not np.isfinite(np.asarray(raw[name])).all():
                raise FloatingPointError(f"{record.problem_id}/{teacher} {name} is non-finite")
        expected_family = "mv_tf1-5" if record.variable_mode == MIXED_INTEGER_MODE else "pom_tf1-5"
        scalar_expectations = {
            "format": POM_TF_SUPERVISION_FORMAT,
            "population_encoding": "initial_then_delta_float16",
            "algorithm": teacher,
            "teacher_name": teacher,
            "problem_family": expected_family,
            "problem_id": record.problem_id,
            "function_id": record.function_id,
            "instance_id": record.instance_id,
            "task_id": record.instance_id,
            "repeat_id": 0,
            "split": record.split,
            "n_generations": 99,
            "n_pop": 100,
            "n_dim": dim,
            "teacher_n_gt": 150 if teacher == "gtde150" else 0,
            "problem_fingerprint_sha256": record.fingerprint_sha256,
        }
        for name, expected in scalar_expectations.items():
            if _read_scalar(raw, name) != expected:
                raise ValueError(f"{record.problem_id}/{teacher} {name} differs from {expected!r}")
        if record.variable_mode == MIXED_INTEGER_MODE:
            for name in ("variable_mode", "integer_step", "integer_indices"):
                if name not in raw.files:
                    raise ValueError(f"{record.problem_id}/{teacher} missing {name}")
            if _read_scalar(raw, "variable_mode") != record.variable_mode:
                raise ValueError(f"{record.problem_id}/{teacher} variable mode drift")
            if float(_read_scalar(raw, "integer_step")) != record.integer_step:
                raise ValueError(f"{record.problem_id}/{teacher} integer step drift")
            if not np.array_equal(
                np.asarray(raw["integer_indices"], dtype=np.int64),
                np.asarray(record.integer_indices, dtype=np.int64),
            ):
                raise ValueError(f"{record.problem_id}/{teacher} integer index drift")
        if not np.array_equal(np.asarray(raw["omega"]), record.omega_array):
            raise ValueError(f"{record.problem_id}/{teacher} omega drift")
        if not np.array_equal(
            np.asarray(raw["optimum_x"]),
            POMTFProblem(record).optimum_x,
        ):
            raise ValueError(f"{record.problem_id}/{teacher} optimum drift")
        crossover = np.asarray(raw["crossover_mask"], dtype=np.bool_)
        delta = np.asarray(raw["teacher_delta"], dtype=np.float32)
        return {
            "algorithm_fes": int(_read_scalar(raw, "teacher_algorithm_fes")),
            "actual_objective_rows": int(_read_scalar(raw, "actual_objective_rows")),
            "crossover_fraction": float(crossover.mean()),
            "teacher_delta_rms": float(np.sqrt(np.mean(np.square(delta)))),
        }


def _audit_job(job: AuditJob) -> tuple[dict[str, object], TrajectoryRun]:
    path = Path(job.path)
    root = Path(job.root)
    record = job.record
    member_name = supervision_member_name(record, 0)
    with tarfile.open(path, mode="r") as archive:
        metadata_file = archive.extractfile("_meta.json")
        if metadata_file is None:
            raise ValueError(f"{path} has no _meta.json")
        metadata = json.loads(metadata_file.read().decode())
        member_names = {
            member.name for member in archive.getmembers() if member.name.endswith(".npz")
        }
        expected_metadata = (
            metadata.get("format") == SHARD_FORMAT
            and metadata.get("trajectory_format") == POM_TF_SUPERVISION_FORMAT
            and metadata.get("teacher") == job.teacher
            and metadata.get("problem_id") == record.problem_id
            and metadata.get("problem_fingerprint_sha256") == record.fingerprint_sha256
            and metadata.get("task_id") == record.instance_id
            and metadata.get("repeat_ids") == [0]
            and metadata.get("population_states") == 100
            and metadata.get("population_size") == 100
        )
        if not expected_metadata or member_names != {member_name}:
            raise ValueError(f"{path} metadata/member contract drift")
        member = archive.extractfile(member_name)
        if member is None:
            raise FileNotFoundError(f"{path}::{member_name}")
        statistics = _audit_member(
            member.read(),
            record=record,
            teacher=job.teacher,
        )
    entry = {
        "path": str(path.relative_to(root)),
        "teacher": job.teacher,
        "problem_id": record.problem_id,
        "split": record.split,
        "dim": record.dim,
        "function_id": record.function_id,
        "task_id": record.instance_id,
        "repeat_ids": [0],
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        **statistics,
    }
    run = TrajectoryRun(
        path=str(path),
        function_id=record.function_id,
        instance_id=record.instance_id,
        repeat_id=0,
        dim=record.dim,
        population_size=100,
        generations=99,
        storage_member=member_name,
        teacher=job.teacher,
    )
    return entry, run


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit and merge three R0 POM-TF teacher datasets."
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--train-task-ids", default="0-99")
    parser.add_argument("--val-task-ids", default="100-107")
    parser.add_argument(
        "--teachers",
        default=",".join(SUPPORTED_TEACHERS),
        help="Comma-separated teacher subset; the default preserves the old pipeline.",
    )
    parser.add_argument("--dimensions", default="20,50,100,200")
    parser.add_argument("--functions", default="1-5")
    parser.add_argument("--history-length", type=int, default=5)
    parser.add_argument("--base-seed", type=int, default=20260820)
    parser.add_argument(
        "--variable-mode",
        choices=VARIABLE_MODES,
        default="continuous",
    )
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--log-every", type=int, default=100)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = args.root.expanduser().resolve()
    dimensions = parse_int_set(args.dimensions)
    functions = parse_int_set(args.functions)
    teachers = tuple(item.strip() for item in args.teachers.split(",") if item.strip())
    if not teachers or any(teacher not in SUPPORTED_TEACHERS for teacher in teachers):
        raise ValueError(f"teachers must be a non-empty subset of {SUPPORTED_TEACHERS}")
    task_ids_by_split = {"train": parse_int_set(args.train_task_ids)}
    if args.val_task_ids.strip():
        task_ids_by_split["val"] = parse_int_set(args.val_task_ids)
    if dimensions != SUPPORTED_DIMENSIONS or functions != (1, 2, 3, 4, 5):
        raise ValueError("protocol requires TF1-TF5 and D20/D50/D100/D200")
    snapshot = root / "snapshot"
    if snapshot.exists():
        raise FileExistsError(f"snapshot already exists: {snapshot}")
    records = [
        build_problem_record(
            function_id=function_id,
            dim=dim,
            instance_id=task_id,
            split=split,
            base_seed=args.base_seed,
            teacher_n_gt=0,
            population_size=100,
            population_states=100,
            variable_mode=args.variable_mode,
        )
        for split in task_ids_by_split
        for dim in dimensions
        for function_id in functions
        for task_id in task_ids_by_split[split]
    ]
    jobs: list[AuditJob] = []
    for teacher in teachers:
        for record in records:
            path = (
                root
                / teacher
                / record.split
                / f"d{record.dim}"
                / f"TF{record.function_id:02d}"
                / f"{record.problem_id}.tar"
            )
            if not path.is_file():
                raise FileNotFoundError(path)
            jobs.append(AuditJob(str(path), str(root), teacher, record))
    entries: list[dict[str, object]] = []
    runs_by_split: dict[str, list[TrajectoryRun]] = {split: [] for split in task_ids_by_split}
    counts: Counter[tuple[str, str, int, int]] = Counter()
    started = time.perf_counter()
    context = mp.get_context("fork")
    with context.Pool(processes=args.workers) as pool:
        for index, (entry, run) in enumerate(
            pool.imap_unordered(_audit_job, jobs, chunksize=1),
            start=1,
        ):
            entries.append(entry)
            runs_by_split[str(entry["split"])].append(run)
            counts[
                (
                    str(entry["teacher"]),
                    str(entry["split"]),
                    int(entry["dim"]),
                    int(entry["function_id"]),
                )
            ] += 1
            if index % args.log_every == 0 or index == len(jobs):
                print(
                    f"audited={index}/{len(jobs)} elapsed={time.perf_counter() - started:.1f}s",
                    flush=True,
                )
    entries.sort(
        key=lambda item: (
            str(item["split"]),
            int(item["dim"]),
            int(item["function_id"]),
            int(item["task_id"]),
            str(item["teacher"]),
        )
    )
    snapshot.mkdir(parents=True)
    manifests: dict[str, str] = {}
    manifest_sha256: dict[str, str] = {}
    windows: dict[str, int] = {}
    for split, runs in runs_by_split.items():
        manifest = make_manifest(
            split=split,
            history_length=args.history_length,
            population_size=100,
            runs=runs,
        )
        path = snapshot / f"{split}_manifest.json"
        write_manifest(path, manifest)
        manifests[split] = str(path)
        manifest_sha256[split] = sha256_file(path)
        windows[split] = manifest.num_windows
    all_train_manifest = make_manifest(
        split="train",
        history_length=args.history_length,
        population_size=100,
        runs=(run for split in task_ids_by_split for run in runs_by_split[split]),
    )
    all_train_path = snapshot / "all_train_manifest.json"
    write_manifest(all_train_path, all_train_manifest)
    manifests["all_train"] = str(all_train_path)
    manifest_sha256["all_train"] = sha256_file(all_train_path)
    windows["all_train"] = all_train_manifest.num_windows
    ready_manifest = snapshot / "ready_manifest.jsonl"
    ready_manifest.write_text(
        "".join(json.dumps(entry, sort_keys=True) + "\n" for entry in entries)
    )
    summary = {
        "format": (
            "mv_tf_teacher_r0_snapshot_v1"
            if args.variable_mode == MIXED_INTEGER_MODE
            else "pom_tf_three_teacher_r0_snapshot_v1"
            if teachers == SUPPORTED_TEACHERS
            else "pom_tf_teacher_r0_snapshot_v1"
        ),
        "status": "ready",
        "problem_family": ("mv_tf1-5" if args.variable_mode == MIXED_INTEGER_MODE else "pom_tf1-5"),
        "variable_mode": args.variable_mode,
        "teachers": list(teachers),
        "dimensions": list(dimensions),
        "functions": list(functions),
        "train_task_ids": list(task_ids_by_split["train"]),
        "val_task_ids": list(task_ids_by_split.get("val", ())),
        "repeat_ids": [0],
        "optimization_role": {
            "all_source_splits": "train",
            "held_out_validation": False,
            "checkpoint_selection": "final one-epoch checkpoint",
        },
        "population_states": 100,
        "population_size": 100,
        "history_length": args.history_length,
        "mathematical_tasks": len(records),
        "trajectories": len(entries),
        "windows": windows,
        "counts": {
            f"{teacher}/{split}/D{dim}/TF{function_id}": count
            for (teacher, split, dim, function_id), count in sorted(counts.items())
        },
        "total_bytes": sum(int(entry["size_bytes"]) for entry in entries),
        "ready_manifest": str(ready_manifest),
        "ready_manifest_sha256": sha256_file(ready_manifest),
        "manifests": manifests,
        "manifest_sha256": manifest_sha256,
        "elapsed_seconds": time.perf_counter() - started,
        "finished_unix": time.time(),
    }
    (snapshot / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
