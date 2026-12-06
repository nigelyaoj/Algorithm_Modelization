from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

from a2m.cli import option_arguments


def generation_commands(scenario: str, root: Path, workers: int) -> list[list[str]]:
    root = root.resolve()
    commands = []

    def add(module: str, **options: object) -> None:
        commands.append(
            [sys.executable, "-m", f"a2m.datasets.{module}", *option_arguments(options)]
        )

    if scenario == "surrogate":
        add(
            "generate_high_dim",
            out_root=root,
            split="train",
            instance_ids="0-99",
            dimensions="500",
            functions="1-5",
            repeat_ids="0-9",
            base_seed=20260817,
            population_states=100,
            population_size=100,
            n_gt=150,
            workers=workers,
            state_path=root / "states/gtde_d500.json",
        )
        add("high_dim_manifest", root=root, workers=workers)
        return commands
    teachers = (
        ("gtde150", "gp_logei_ga", "projected_lion") if scenario == "continuous" else ("gtde150",)
    )
    splits = (
        (("train", "0-99"), ("val", "100-107"))
        if scenario == "continuous"
        else (("train", "0-107"),)
    )
    mode = "continuous" if scenario == "continuous" else "mixed-integer"
    for teacher in teachers:
        for split, task_ids in splits:
            add(
                "generate",
                teacher=teacher,
                out_root=root,
                split=split,
                task_ids=task_ids,
                dimensions="20,50,100,200",
                functions="1-5",
                base_seed=20260820,
                workers=workers,
                variable_mode=mode,
                state_path=root / "states" / f"{teacher}_{split}.json",
            )
    add(
        "finalize",
        root=root,
        train_task_ids="0-99" if scenario == "continuous" else "0-107",
        val_task_ids="100-107" if scenario == "continuous" else "",
        teachers=",".join(teachers),
        dimensions="20,50,100,200",
        functions="1-5",
        history_length=5,
        base_seed=20260820,
        workers=workers,
        variable_mode=mode,
    )
    return commands


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect A2M teacher trajectories")
    parser.add_argument("--scenario", choices=("continuous", "mixed", "surrogate"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    environment = os.environ.copy()
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        environment[name] = "1"
    for command in generation_commands(args.scenario, args.out, args.workers):
        print(shlex.join(command), flush=True)
        subprocess.run(command, env=environment, check=True)
