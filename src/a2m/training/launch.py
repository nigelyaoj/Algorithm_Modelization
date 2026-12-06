from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

from a2m.cli import option_arguments
from a2m.io import write_json
from a2m.paths import RELEASE_ROOT


def training_command(args: argparse.Namespace, overrides: list[str]) -> list[str]:
    config_path = args.config or RELEASE_ROOT / "configs" / f"{args.scenario}.json"
    config = json.loads(config_path.read_text())
    if args.stage not in config:
        raise ValueError(f"{args.scenario} has no {args.stage} stage")
    options = dict(config[args.stage])
    options["out_dir"] = str(args.out.resolve())
    if args.stage in {"pretrain", "surrogate"}:
        if args.manifest is None or not args.manifest.is_file():
            raise FileNotFoundError("--manifest must name an existing trajectory manifest")
        key = "train_manifest" if args.stage == "pretrain" else "manifest"
        options[key] = str(args.manifest.resolve())
    if args.stage == "online":
        if args.initialize is None or not args.initialize.is_file():
            raise FileNotFoundError("--initialize must name the supervised checkpoint")
        options["initialize_model"] = str(args.initialize.resolve())
    module = f"a2m.training.{args.stage}.trainer"
    command = [sys.executable, "-m"]
    if args.gpus > 1:
        command += [
            "torch.distributed.run",
            "--standalone",
            f"--nproc_per_node={args.gpus}",
            "--module",
        ]
    return [*command, module, *option_arguments(options), *overrides]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train an A2M policy or surrogate")
    parser.add_argument("--scenario", choices=("continuous", "mixed", "expensive"), required=True)
    parser.add_argument("--stage", choices=("pretrain", "online", "surrogate"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--initialize", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--gpus", type=int, default=1)
    parser.add_argument("--memory-efficient", action="store_true")
    args, overrides = parser.parse_known_args()
    if args.gpus < 1:
        parser.error("--gpus must be positive")
    if args.stage == "surrogate" and args.gpus != 1:
        parser.error("surrogate training uses one GPU")
    if args.memory_efficient and args.stage != "pretrain":
        parser.error("--memory-efficient applies to supervised pretraining")
    command = training_command(args, overrides)
    print(shlex.join(command), flush=True)
    if args.out.exists():
        raise FileExistsError(f"Choose a new training output directory: {args.out}")
    environment = os.environ.copy()
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        environment.setdefault(name, "1")
    environment["A2M_MEMORY_EFFICIENT"] = "1" if args.memory_efficient else "0"
    record = args.out.parent / f"{args.out.name}.launch.json"
    write_json(record, {"command": command, "status": "running"})
    result = subprocess.run(command, env=environment, check=False)
    write_json(
        record,
        {
            "command": command,
            "status": "complete" if result.returncode == 0 else "failed",
            "returncode": result.returncode,
        },
    )
    raise SystemExit(result.returncode)
