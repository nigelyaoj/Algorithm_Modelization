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
from a2m.datasets.generate_high_dim import (
    SHARD_FORMAT,
    SUPPORTED_DIMENSIONS,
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
    "problem_family",
    "problem_id",
    "function_id",
    "instance_id",
    "repeat_id",
    "task_seed",
    "seed",
    "split",
    "teacher_n_gt",
    "problem_fingerprint_sha256",
}


@dataclass(frozen=True)
class AuditJob:
    path: str
    root: str
    record: object


def _audit_job(job: AuditJob) -> tuple[dict[str, object], list[TrajectoryRun]]:
    return _audit_shard(
        Path(job.path),
        root=Path(job.root),
        record=job.record,
    )


def _atomic_write_json(path: Path, payload: dict[str, object]) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    temporary.replace(path)


def _read_scalar(raw: np.lib.npyio.NpzFile, name: str) -> object:
    return np.asarray(raw[name]).item()


def _audit_member(
    payload: bytes,
    *,
    record: object,
    repeat_id: int,
) -> None:
    dim = int(record.dim)
    with np.load(io.BytesIO(payload), allow_pickle=False) as raw:
        missing = REQUIRED_ARRAYS.difference(raw.files)
        if missing:
            raise ValueError(f"{record.problem_id} R{repeat_id} missing arrays {sorted(missing)}")
        ela_fields = [name for name in raw.files if name.lower().startswith("ela")]
        if ela_fields:
            raise ValueError(f"unexpected ELA fields: {ela_fields}")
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
                    f"{record.problem_id} R{repeat_id} {name} "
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
                raise FloatingPointError(f"{record.problem_id} R{repeat_id} {name} is non-finite")
        scalar_expectations = {
            "format": POM_TF_SUPERVISION_FORMAT,
            "population_encoding": "initial_then_delta_float16",
            "problem_family": "pom_tf1-5",
            "problem_id": record.problem_id,
            "function_id": record.function_id,
            "instance_id": record.instance_id,
            "repeat_id": repeat_id,
            "split": record.split,
            "n_generations": 99,
            "n_pop": 100,
            "n_dim": dim,
            "teacher_n_gt": 150,
            "problem_fingerprint_sha256": record.fingerprint_sha256,
        }
        for name, expected in scalar_expectations.items():
            if _read_scalar(raw, name) != expected:
                raise ValueError(
                    f"{record.problem_id} R{repeat_id} {name} differs from {expected!r}"
                )
        if not np.array_equal(np.asarray(raw["omega"]), record.omega_array):
            raise ValueError(f"{record.problem_id} R{repeat_id} omega drift")
        expected_optimum = POMTFProblem(record).optimum_x
        if not np.array_equal(np.asarray(raw["optimum_x"]), expected_optimum):
            raise ValueError(f"{record.problem_id} R{repeat_id} optimum drift")


def _audit_shard(
    path: Path,
    *,
    root: Path,
    record: object,
) -> tuple[dict[str, object], list[TrajectoryRun]]:
    expected_members = {
        supervision_member_name(record, repeat_id): repeat_id for repeat_id in range(10)
    }
    runs: list[TrajectoryRun] = []
    with tarfile.open(path, mode="r") as archive:
        metadata_file = archive.extractfile("_meta.json")
        if metadata_file is None:
            raise ValueError(f"{path} has no _meta.json")
        metadata = json.loads(metadata_file.read().decode("utf-8"))
        member_names = {
            member.name for member in archive.getmembers() if member.name.endswith(".npz")
        }
        if member_names != set(expected_members):
            raise ValueError(f"{path} trajectory member set differs")
        if (
            metadata.get("format") != SHARD_FORMAT
            or metadata.get("trajectory_format") != POM_TF_SUPERVISION_FORMAT
            or metadata.get("problem_id") != record.problem_id
            or metadata.get("problem_fingerprint_sha256") != record.fingerprint_sha256
            or metadata.get("repeat_ids") != list(range(10))
            or metadata.get("teacher_n_gt") != 150
            or metadata.get("population_states") != 100
            or metadata.get("population_size") != 100
            or metadata.get("ela") is not False
        ):
            raise ValueError(f"{path} metadata contract drift")
        for member_name, repeat_id in sorted(expected_members.items(), key=lambda item: item[1]):
            member = archive.extractfile(member_name)
            if member is None:
                raise FileNotFoundError(f"{path}::{member_name}")
            _audit_member(member.read(), record=record, repeat_id=repeat_id)
            runs.append(
                TrajectoryRun(
                    path=str(path),
                    function_id=record.function_id,
                    instance_id=record.instance_id,
                    repeat_id=repeat_id,
                    dim=record.dim,
                    population_size=100,
                    generations=99,
                    storage_member=member_name,
                )
            )
    entry = {
        "path": str(path.relative_to(root)),
        "problem_id": record.problem_id,
        "split": record.split,
        "dim": record.dim,
        "function_id": record.function_id,
        "instance_id": record.instance_id,
        "repeat_ids": list(range(10)),
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }
    return entry, runs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit POM TF1--TF5 GTDE supervision and freeze manifests."
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--train-instance-ids", default="0-99")
    parser.add_argument("--val-instance-ids", default="100-107")
    parser.add_argument("--dimensions", default="20,50,100,200")
    parser.add_argument("--functions", default="1-5")
    parser.add_argument("--history-length", type=int, default=5)
    parser.add_argument("--base-seed", type=int, default=20260817)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--log-every", type=int, default=25)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = args.root.expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    if args.workers < 1:
        raise ValueError("workers must be positive")
    dimensions = parse_int_set(args.dimensions)
    functions = parse_int_set(args.functions)
    instances_by_split = {
        "train": parse_int_set(args.train_instance_ids),
        "val": parse_int_set(args.val_instance_ids),
    }
    unsupported_dimensions = sorted(set(dimensions).difference(SUPPORTED_DIMENSIONS))
    if unsupported_dimensions or functions != (1, 2, 3, 4, 5):
        raise ValueError(
            "finalization requires TF1--TF5 and dimensions selected from "
            f"{SUPPORTED_DIMENSIONS}; unsupported={unsupported_dimensions}"
        )
    snapshot = root / "snapshot"
    if snapshot.exists():
        raise FileExistsError(f"snapshot already exists: {snapshot}")
    state_path = root / "_generation" / "finalize_state.json"
    state_path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write_json(
        state_path,
        {"status": "auditing", "started_unix": time.time()},
    )
    expected_records = [
        build_problem_record(
            function_id=function_id,
            dim=dim,
            instance_id=instance_id,
            split=split,
            base_seed=args.base_seed,
            teacher_n_gt=150,
            population_size=100,
            population_states=100,
        )
        for split in ("train", "val")
        for dim in dimensions
        for function_id in functions
        for instance_id in instances_by_split[split]
    ]
    entries: list[dict[str, object]] = []
    runs_by_split: dict[str, list[TrajectoryRun]] = {"train": [], "val": []}
    counts: Counter[tuple[str, int, int]] = Counter()
    total_bytes = 0
    started = time.perf_counter()
    try:
        jobs: list[AuditJob] = []
        for record in expected_records:
            path = (
                root
                / record.split
                / f"d{record.dim}"
                / f"TF{record.function_id:02d}"
                / f"{record.problem_id}.tar"
            )
            if not path.is_file():
                raise FileNotFoundError(path)
            jobs.append(AuditJob(str(path), str(root), record))
        context = mp.get_context("fork")
        with context.Pool(processes=args.workers) as pool:
            for index, (entry, runs) in enumerate(
                pool.imap_unordered(_audit_job, jobs, chunksize=1),
                start=1,
            ):
                entries.append(entry)
                split = str(entry["split"])
                dim = int(entry["dim"])
                function_id = int(entry["function_id"])
                runs_by_split[split].extend(runs)
                counts[(split, dim, function_id)] += 1
                total_bytes += int(entry["size_bytes"])
                if index % args.log_every == 0 or index == len(expected_records):
                    elapsed = time.perf_counter() - started
                    print(
                        f"audited={index}/{len(expected_records)} elapsed={elapsed:.1f}s",
                        flush=True,
                    )
                    _atomic_write_json(
                        state_path,
                        {
                            "status": "auditing",
                            "problems_completed": index,
                            "problems_total": len(expected_records),
                            "elapsed_seconds": elapsed,
                        },
                    )
        entries.sort(
            key=lambda item: (
                str(item["split"]),
                int(item["dim"]),
                int(item["function_id"]),
                int(item["instance_id"]),
            )
        )
        snapshot.mkdir(parents=True)
        manifests: dict[str, str] = {}
        manifest_sha256: dict[str, str] = {}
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
        ready_manifest = snapshot / "ready_manifest.jsonl"
        ready_manifest.write_text(
            "".join(json.dumps(entry, sort_keys=True) + "\n" for entry in entries),
            encoding="utf-8",
        )
        summary = {
            "format": "pom_tf_gtde_supervision_snapshot_v1",
            "status": "ready",
            "problem_family": "pom_tf1-5",
            "dimensions": list(dimensions),
            "functions": list(functions),
            "train_instance_ids": list(instances_by_split["train"]),
            "val_instance_ids": list(instances_by_split["val"]),
            "repeat_ids": list(range(10)),
            "teacher_n_gt": 150,
            "population_states": 100,
            "population_size": 100,
            "history_length": args.history_length,
            "ela": False,
            "problems": len(entries),
            "trajectories": len(entries) * 10,
            "windows": {
                split: sum(run.window_count(args.history_length) for run in runs)
                for split, runs in runs_by_split.items()
            },
            "counts": {
                f"{split}/D{dim}/TF{function_id}": count
                for (split, dim, function_id), count in sorted(counts.items())
            },
            "total_bytes": total_bytes,
            "ready_manifest": str(ready_manifest),
            "ready_manifest_sha256": sha256_file(ready_manifest),
            "manifests": manifests,
            "manifest_sha256": manifest_sha256,
            "elapsed_seconds": time.perf_counter() - started,
            "finished_unix": time.time(),
        }
        _atomic_write_json(snapshot / "summary.json", summary)
        _atomic_write_json(state_path, summary)
        print(json.dumps(summary, sort_keys=True), flush=True)
    except BaseException as error:
        _atomic_write_json(
            state_path,
            {
                "status": "failed",
                "error": f"{type(error).__name__}: {error}",
                "elapsed_seconds": time.perf_counter() - started,
            },
        )
        raise


if __name__ == "__main__":
    main()
