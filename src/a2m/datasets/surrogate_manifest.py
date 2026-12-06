from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

from a2m.history.manifest import (
    load_manifest,
    make_manifest,
    write_manifest,
)
from a2m.history.trajectory import TrajectoryRun
from a2m.io import sha256_file

LOW_DIMENSIONS = frozenset((20, 50, 100, 200))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="A2M experiment")
    parser.add_argument("--low-manifest", required=True)
    parser.add_argument("--d500-manifest", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--source-prefix", default="")
    parser.add_argument(
        "--destination-prefix",
        default="",
    )
    parser.add_argument("--d500-teacher", default="gtde150")
    return parser.parse_args()


def rewrite_run_path(
    run: TrajectoryRun,
    *,
    source_prefix: str,
    destination_prefix: str,
    default_teacher: str,
) -> TrajectoryRun:
    path = run.path
    if path == source_prefix or path.startswith(source_prefix + "/"):
        path = destination_prefix + path[len(source_prefix) :]
    return replace(run, path=path, teacher=run.teacher or default_teacher)


def main() -> None:
    args = parse_args()
    low_path = Path(args.low_manifest).expanduser().resolve()
    d500_path = Path(args.d500_manifest).expanduser().resolve()
    output_path = Path(args.out).expanduser().resolve()
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite derived manifest: {output_path}")
    low = load_manifest(low_path)
    high = load_manifest(d500_path)
    protocols = {
        (low.history_length, low.population_size),
        (high.history_length, high.population_size),
    }
    if len(protocols) != 1:
        raise ValueError(f"source manifest protocol mismatch: {sorted(protocols)}")

    low_runs = [run for run in low.runs if run.dim in LOW_DIMENSIONS]
    d500_runs = [
        rewrite_run_path(
            run,
            source_prefix=args.source_prefix.rstrip("/"),
            destination_prefix=args.destination_prefix.rstrip("/"),
            default_teacher=args.d500_teacher,
        )
        for run in high.runs
        if run.dim == 500
    ]
    if not low_runs or not d500_runs:
        raise ValueError(
            f"source coverage is empty: low_runs={len(low_runs)} d500_runs={len(d500_runs)}"
        )
    merged = make_manifest(
        split="x2y_train_d20_500",
        history_length=low.history_length,
        population_size=low.population_size,
        runs=(*low_runs, *d500_runs),
    )
    if {run.dim for run in merged.runs} != {20, 50, 100, 200, 500}:
        raise AssertionError("derived manifest dimension coverage is incomplete")
    write_manifest(output_path, merged)
    summary = {
        "format": "x2y_d20_500_derived_manifest_v1",
        "source_archives_copied": False,
        "output": str(output_path),
        "sources": [
            {"path": str(low_path), "sha256": sha256_file(low_path)},
            {"path": str(d500_path), "sha256": sha256_file(d500_path)},
        ],
        "path_rewrite": {
            "source_prefix": args.source_prefix,
            "destination_prefix": args.destination_prefix,
        },
        "empty_d500_teacher_replacement": args.d500_teacher,
        "dimensions": [20, 50, 100, 200, 500],
        "runs": len(merged.runs),
        "windows": merged.num_windows,
    }
    summary_path = output_path.with_suffix(output_path.suffix + ".summary.json")
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
