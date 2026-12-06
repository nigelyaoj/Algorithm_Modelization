from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
from pathlib import Path

from a2m.datasets.audit_high_dim import _audit_shard
from a2m.history.manifest import make_manifest, write_manifest
from a2m.history.trajectory import TrajectoryRun
from a2m.io import write_json
from a2m.problems import build_problem_record


def audit_shard(key: tuple[int, int], root: Path) -> tuple[dict[str, object], list[TrajectoryRun]]:
    function, task = key
    record = build_problem_record(
        function_id=function,
        dim=500,
        instance_id=task,
        split="train",
        base_seed=20260817,
        teacher_n_gt=150,
        population_size=100,
        population_states=100,
    )
    archive = root / "train/d500" / f"TF{function:02d}" / f"{record.problem_id}.tar"
    metadata, runs = _audit_shard(archive, root=root, record=record)
    return metadata, [replace(run, teacher="gtde150") for run in runs]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the D500 GTDE trajectory manifest")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    root = args.root.resolve()
    output = root / "snapshot"
    if output.exists():
        raise FileExistsError(output)
    keys = [(function, task) for function in range(1, 6) for task in range(100)]
    audit, runs = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for metadata, trajectories in pool.map(partial(audit_shard, root=root), keys):
            audit.append(metadata)
            runs.extend(trajectories)
    manifest = make_manifest(split="train", history_length=5, population_size=100, runs=runs)
    if len(manifest.runs) != 5000 or manifest.num_windows != 475000:
        raise ValueError("Expected 5,000 D500 trajectories and 475,000 windows")
    output.mkdir()
    write_manifest(output / "train_manifest.json", manifest)
    write_json(output / "shard_audit.json", audit)
    write_json(output / "summary.json", {"runs": 5000, "windows": 475000, "base_seed": 20260817})


if __name__ == "__main__":
    main()
