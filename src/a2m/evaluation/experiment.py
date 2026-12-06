from __future__ import annotations

import argparse
import json
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from a2m.io import sha256_file, write_json
from a2m.paths import checkpoint_path

from .config import ExperimentConfig, Paths, parse_int_set
from .expensive import run_a2m_eop
from .problems import SUITES, make_problem
from .variants import run_a2m


@dataclass(frozen=True)
class EvaluationTask:
    scenario: str
    suite: str
    function: int
    dimension: int
    repeat: int
    seed: int

    @property
    def key(self) -> str:
        return f"{self.suite}/D{self.dimension}/F{self.function:02d}/R{self.repeat:02d}"


@dataclass(frozen=True)
class EvaluationSettings:
    device: str
    budget: int
    generations: int
    checkpoint: Path
    surrogate: Path | None
    output: Path
    threads: int = 1


def make_tasks(
    scenario: str,
    suites: tuple[str, ...],
    functions: tuple[int, ...] | None,
    dimensions: tuple[int, ...] | None,
    repeats: tuple[int, ...],
    base_seed: int,
) -> list[EvaluationTask]:
    allowed = {"mvbbob", "eopccv"} if scenario == "mixed" else {"bbob", "cec2020", "cec2026"}
    if not suites or set(suites) - allowed:
        raise ValueError(f"{scenario} requires suites from {sorted(allowed)}")
    if not repeats or min(repeats) < 0:
        raise ValueError("Repeats must be nonnegative")
    tasks = []
    for suite in suites:
        spec = SUITES[suite]
        selected_functions = functions or tuple(sorted(spec.function_ids))
        selected_dimensions = dimensions or tuple(sorted(spec.dimensions))
        if set(selected_functions) - spec.function_ids:
            raise ValueError(f"Invalid functions for {suite}: {selected_functions}")
        for dimension in selected_dimensions:
            for function in selected_functions:
                if not spec.supports_dimension(function, dimension):
                    raise ValueError(f"Unsupported {suite} F{function} D{dimension}")
                for repeat in repeats:
                    seed = base_seed + function * 100_000 + repeat
                    tasks.append(EvaluationTask(scenario, suite, function, dimension, repeat, seed))
    return tasks


def evaluate_task(task: EvaluationTask, settings: EvaluationSettings) -> dict[str, object]:
    torch.set_num_threads(settings.threads)
    torch.set_default_dtype(torch.float64)
    np.random.seed(task.seed)
    torch.manual_seed(task.seed)
    config = ExperimentConfig(
        algorithms=("a2m",),
        suite_configs={},
        repeats=(task.repeat,),
        budget=settings.budget,
        default_generations=settings.generations,
        default_population_size=100,
        base_seed=0,
        device=settings.device,
        paths=Paths(settings.output),
    )
    problem = make_problem(config, task.suite, task.function, None, task.dimension)
    arguments = dict(
        problem=problem,
        seed=task.seed,
        budget=settings.budget,
        generation_cap=settings.generations,
        requested_device=settings.device,
    )
    if task.scenario == "expensive":
        result = run_a2m_eop(
            **arguments,
            x2y_checkpoint=settings.surrogate,
            history_checkpoint=settings.checkpoint,
            suite=task.suite,
            function=task.function,
            repeat=task.repeat,
        )
    else:
        result = run_a2m(**arguments, checkpoint=settings.checkpoint, scenario=task.scenario)
    if result.fes != settings.budget or problem.evaluations != settings.budget:
        raise RuntimeError(
            f"Expected {settings.budget} evaluations; observed {problem.evaluations}"
        )
    output = settings.output / task.key
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output / "trajectory.npz",
        fe=result.fe,
        best_raw=result.best_raw,
        regret=result.regret,
        generation_best_raw=result.generation_best_raw,
        evaluated_fitness=np.asarray(problem.fitness_trace, dtype=np.float64),
    )
    record = {
        **asdict(task),
        "evaluations": result.fes,
        "generations": result.generations,
        "best_raw": float(result.best_raw[-1]),
        "elapsed_seconds": result.elapsed_seconds,
    }
    write_json(output / "result.json", record)
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate A2M under the paper protocol")
    parser.add_argument("--scenario", choices=("continuous", "mixed", "expensive"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--suites")
    parser.add_argument("--functions")
    parser.add_argument("--dimensions")
    parser.add_argument("--repeats", default="0-19")
    parser.add_argument("--base-seed", type=int, default=20260609)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--surrogate", type=Path)
    parser.add_argument("--budget", type=int)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    if min(args.workers, args.threads, args.shards) < 1 or not 0 <= args.shard_index < args.shards:
        parser.error("Worker/thread/shard counts must be positive; shard index must be in range")
    default_suites = "mvbbob,eopccv" if args.scenario == "mixed" else "bbob,cec2020,cec2026"
    tasks = make_tasks(
        args.scenario,
        tuple((args.suites or default_suites).split(",")),
        parse_int_set(args.functions) if args.functions else None,
        parse_int_set(args.dimensions) if args.dimensions else None,
        parse_int_set(args.repeats),
        args.base_seed,
    )
    tasks = tasks[args.shard_index :: args.shards]
    budget = (
        args.budget if args.budget is not None else 300 if args.scenario == "expensive" else 10000
    )
    if args.scenario == "expensive" and budget != 300:
        parser.error("Expensive optimization uses exactly 300 evaluations")
    if args.scenario != "expensive" and (budget < 100 or budget % 100):
        parser.error("Standard evaluation budgets must be positive multiples of 100")
    policy = args.checkpoint or checkpoint_path(
        "mixed" if args.scenario == "mixed" else "continuous"
    )
    surrogate = (
        (args.surrogate or checkpoint_path("surrogate")) if args.scenario == "expensive" else None
    )
    settings = EvaluationSettings(
        args.device,
        budget,
        max(100, budget // 100),
        policy.resolve(),
        surrogate.resolve() if surrogate else None,
        args.out.resolve(),
        args.threads,
    )
    contract = {
        "scenario": args.scenario,
        "budget": budget,
        "device": args.device,
        "policy_sha256": sha256_file(policy),
        "surrogate_sha256": sha256_file(surrogate) if surrogate else None,
        "tasks": [asdict(task) for task in tasks],
    }
    print(
        f"{len(tasks)} runs, {args.workers} workers, device={args.device}, budget={budget}",
        flush=True,
    )
    config_path = settings.output / f"config_{args.shard_index}.json"
    if config_path.exists() and json.loads(config_path.read_text()) != contract:
        raise ValueError(f"Existing evaluation configuration differs: {config_path}")
    write_json(config_path, contract)
    pending = []
    for task in tasks:
        path = settings.output / task.key / "result.json"
        if path.exists():
            saved = json.loads(path.read_text())
            if (
                any(saved.get(key) != value for key, value in asdict(task).items())
                or saved.get("evaluations") != budget
            ):
                raise ValueError(f"Incompatible result: {path}")
        else:
            pending.append(task)
    started = time.perf_counter()
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        futures = [pool.submit(evaluate_task, task, settings) for task in pending]
        for completed, future in enumerate(as_completed(futures), 1):
            record = future.result()
            print(
                f"{completed}/{len(pending)} {record['suite']} D{record['dimension']} F{record['function']} R{record['repeat']} best={record['best_raw']:.8g}",
                flush=True,
            )
    write_json(
        settings.output / f"summary_{args.shard_index}.json",
        {
            "status": "complete",
            "runs": len(tasks),
            "new_runs": len(pending),
            "elapsed_seconds": time.perf_counter() - started,
        },
    )
