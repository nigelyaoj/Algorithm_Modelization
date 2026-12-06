from __future__ import annotations

import argparse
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

from a2m.cli import parse_int_set
from a2m.data.gtde import GTDEConfig
from a2m.data.gtde_supervision import (
    generate_gtde_supervision_trajectory,
)
from a2m.problems import (
    POM_TF_SUPERVISION_FORMAT,
    POMTFProblem,
    POMTFProblemRecord,
    build_problem_record,
    encode_pom_tf_supervision_npz,
    stable_repeat_seed,
    supervision_member_name,
)

SHARD_FORMAT = "pom_tf1-5_gtde_supervision_problem_shard_v1"
SUPPORTED_DIMENSIONS = (20, 50, 100, 200, 500, 1000)
_ARGS: argparse.Namespace | None = None


@dataclass(frozen=True)
class ProblemKey:
    split: str
    dim: int
    function_id: int
    instance_id: int


@dataclass(frozen=True)
class GenerationResult:
    problem_id: str
    split: str
    dim: int
    function_id: int
    instance_id: int
    status: str
    trajectories: int
    bytes_written: int
    elapsed_seconds: float
    error: str = ""


def _record(key: ProblemKey) -> POMTFProblemRecord:
    assert _ARGS is not None
    return build_problem_record(
        function_id=key.function_id,
        dim=key.dim,
        instance_id=key.instance_id,
        split=key.split,
        base_seed=_ARGS.base_seed,
        teacher_n_gt=_ARGS.n_gt,
        population_size=_ARGS.population_size,
        population_states=_ARGS.population_states,
    )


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
    repeats: tuple[int, ...],
) -> bool:
    if not path.is_file():
        return False
    try:
        with tarfile.open(path, mode="r") as archive:
            meta_member = archive.extractfile("_meta.json")
            if meta_member is None:
                return False
            metadata = json.loads(meta_member.read().decode("utf-8"))
            members = {
                member.name for member in archive.getmembers() if member.name.endswith(".npz")
            }
        expected = {supervision_member_name(record, repeat_id) for repeat_id in repeats}
        return (
            metadata.get("format") == SHARD_FORMAT
            and metadata.get("trajectory_format") == POM_TF_SUPERVISION_FORMAT
            and metadata.get("problem_id") == record.problem_id
            and metadata.get("problem_fingerprint_sha256") == record.fingerprint_sha256
            and tuple(metadata.get("repeat_ids", ())) == repeats
            and members == expected
        )
    except (OSError, tarfile.TarError, json.JSONDecodeError, KeyError, TypeError):
        return False


def _generate_problem(key: ProblemKey) -> GenerationResult:
    assert _ARGS is not None
    started = time.perf_counter()
    record = _record(key)
    repeats = parse_int_set(_ARGS.repeat_ids)
    output = _shard_path(Path(_ARGS.out_root).expanduser().resolve(), record)
    if not _ARGS.force and _validate_existing(
        output,
        record=record,
        repeats=repeats,
    ):
        return GenerationResult(
            problem_id=record.problem_id,
            split=record.split,
            dim=record.dim,
            function_id=record.function_id,
            instance_id=record.instance_id,
            status="skipped",
            trajectories=len(repeats),
            bytes_written=output.stat().st_size,
            elapsed_seconds=time.perf_counter() - started,
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.tmp-{os.getpid()}")
    config = GTDEConfig(
        population_size=_ARGS.population_size,
        n_gt=_ARGS.n_gt,
    )
    problem = POMTFProblem(record)
    metadata = {
        "format": SHARD_FORMAT,
        "trajectory_format": POM_TF_SUPERVISION_FORMAT,
        "problem": record.to_dict(),
        "problem_id": record.problem_id,
        "problem_fingerprint_sha256": record.fingerprint_sha256,
        "repeat_ids": list(repeats),
        "population_states": _ARGS.population_states,
        "population_size": _ARGS.population_size,
        "teacher_n_gt": _ARGS.n_gt,
        "base_seed": _ARGS.base_seed,
        "ela": False,
        "labels": [
            "population",
            "fitness",
            "teacher_delta_pre_crossover",
            "crossover_mask",
            "bound_repair_mask",
            "candidate_fitness",
            "selection_accepted",
            "best_index",
            "f_value",
            "cr_value",
            "donor_indices",
            "label_kind",
        ],
    }
    try:
        with tarfile.open(temporary, mode="w") as archive:
            _add_bytes(
                archive,
                name="_meta.json",
                payload=json.dumps(metadata, indent=2, sort_keys=True).encode("utf-8"),
            )
            for repeat_id in repeats:
                run_seed = stable_repeat_seed(
                    base_seed=_ARGS.base_seed,
                    problem_id=record.problem_id,
                    repeat_id=repeat_id,
                )
                trajectory = generate_gtde_supervision_trajectory(
                    problem=problem,
                    dim=record.dim,
                    seed=run_seed,
                    config=config,
                    population_states=_ARGS.population_states,
                )
                payload = encode_pom_tf_supervision_npz(
                    record=record,
                    repeat_id=repeat_id,
                    seed=run_seed,
                    config=config,
                    trajectory=trajectory,
                )
                _add_bytes(
                    archive,
                    name=supervision_member_name(record, repeat_id),
                    payload=payload,
                )
        temporary.replace(output)
        return GenerationResult(
            problem_id=record.problem_id,
            split=record.split,
            dim=record.dim,
            function_id=record.function_id,
            instance_id=record.instance_id,
            status="done",
            trajectories=len(repeats),
            bytes_written=output.stat().st_size,
            elapsed_seconds=time.perf_counter() - started,
        )
    except Exception as exc:
        temporary.unlink(missing_ok=True)
        return GenerationResult(
            problem_id=record.problem_id,
            split=record.split,
            dim=record.dim,
            function_id=record.function_id,
            instance_id=record.instance_id,
            status="failed",
            trajectories=0,
            bytes_written=0,
            elapsed_seconds=time.perf_counter() - started,
            error=f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}",
        )


def _atomic_write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    temporary.replace(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate GTDE150 supervision on POM TF1--TF5 task instances."
    )
    parser.add_argument("--out-root", required=True)
    parser.add_argument("--split", choices=("train", "val"), required=True)
    parser.add_argument("--instance-ids", required=True)
    parser.add_argument("--dimensions", default="20,50,100,200")
    parser.add_argument("--functions", default="1-5")
    parser.add_argument("--repeat-ids", default="0-9")
    parser.add_argument("--population-states", type=int, default=100)
    parser.add_argument("--population-size", type=int, default=100)
    parser.add_argument("--n-gt", type=int, default=150)
    parser.add_argument("--base-seed", type=int, default=20260817)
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
    instances = parse_int_set(args.instance_ids)
    repeats = parse_int_set(args.repeat_ids)
    if args.workers < 1 or args.num_parts < 1:
        raise ValueError("workers and num-parts must be positive")
    if not 0 <= args.part_index < args.num_parts:
        raise ValueError("part-index must be in [0, num-parts)")
    unsupported_dimensions = sorted(set(dimensions).difference(SUPPORTED_DIMENSIONS))
    if unsupported_dimensions:
        raise ValueError(
            "dimensions must be selected from "
            f"{SUPPORTED_DIMENSIONS}; unsupported={unsupported_dimensions}"
        )
    if functions != (1, 2, 3, 4, 5):
        raise ValueError("this protocol is locked to POM TF1--TF5")
    if repeats != tuple(range(10)):
        raise ValueError("this protocol is locked to R0--R9")
    if (args.population_states, args.population_size, args.n_gt) != (100, 100, 150):
        raise ValueError("this protocol is locked to states100/population100/GTDE150")
    all_keys = [
        ProblemKey(args.split, dim, function_id, instance_id)
        for dim in dimensions
        for function_id in functions
        for instance_id in instances
    ]
    selected = [
        key for index, key in enumerate(all_keys) if index % args.num_parts == args.part_index
    ]
    if args.max_problems > 0:
        selected = selected[: args.max_problems]
    if not selected:
        raise ValueError("generation partition selected no problems")
    _ARGS = args
    state_path = Path(args.state_path).expanduser().resolve()
    started = time.perf_counter()
    counts = {"done": 0, "skipped": 0, "failed": 0}
    trajectories = 0
    bytes_written = 0
    state: dict[str, object] = {
        "format": "pom_tf_gtde_supervision_generation_state_v1",
        "status": "running",
        "split": args.split,
        "part_index": args.part_index,
        "num_parts": args.num_parts,
        "problems_total": len(selected),
        "problems_completed": 0,
        "counts": counts,
        "dimensions": list(dimensions),
        "functions": list(functions),
        "instance_ids": list(instances),
        "repeat_ids": list(repeats),
        "population_states": args.population_states,
        "population_size": args.population_size,
        "teacher_n_gt": args.n_gt,
        "ela": False,
        "started_unix": time.time(),
    }
    _atomic_write_json(state_path, state)
    context = mp.get_context("fork")
    with context.Pool(processes=args.workers) as pool:
        iterator = pool.imap_unordered(_generate_problem, selected, chunksize=1)
        for index, result in enumerate(iterator, start=1):
            counts[result.status] += 1
            trajectories += result.trajectories
            bytes_written += result.bytes_written
            if result.status == "failed":
                print(result.error, file=sys.stderr, flush=True)
            if index % args.log_every == 0 or index == len(selected) or result.status == "failed":
                elapsed = time.perf_counter() - started
                rate = index / max(elapsed, 1.0e-9)
                state.update(
                    {
                        "status": "running",
                        "problems_completed": index,
                        "counts": dict(counts),
                        "trajectories": trajectories,
                        "bytes_written": bytes_written,
                        "elapsed_seconds": elapsed,
                        "eta_seconds": (len(selected) - index) / max(rate, 1.0e-9),
                        "last_result": asdict(result),
                    }
                )
                _atomic_write_json(state_path, state)
                print(
                    f"split={args.split} part={args.part_index} "
                    f"problems={index}/{len(selected)} done={counts['done']} "
                    f"skipped={counts['skipped']} failed={counts['failed']} "
                    f"elapsed={elapsed:.1f}s eta={state['eta_seconds']:.1f}s",
                    flush=True,
                )
    state.update(
        {
            "status": "complete" if counts["failed"] == 0 else "failed",
            "problems_completed": len(selected),
            "counts": dict(counts),
            "trajectories": trajectories,
            "bytes_written": bytes_written,
            "elapsed_seconds": time.perf_counter() - started,
            "eta_seconds": 0.0,
            "finished_unix": time.time(),
        }
    )
    _atomic_write_json(state_path, state)
    if counts["failed"]:
        raise RuntimeError(f"generation had {counts['failed']} failed problems")


if __name__ == "__main__":
    main()
