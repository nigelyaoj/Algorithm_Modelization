from __future__ import annotations

import argparse
import json
import logging
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.optim import AdamW

from a2m.history.manifest import load_manifest
from a2m.io import sha256_file
from a2m.surrogate.data import (
    RandomGenerationSampler,
    load_runs,
    select_runs,
)
from a2m.surrogate.loss import elite_ranking_loss, pairwise_ranking_loss
from a2m.surrogate.model import (
    CurrentPopulationX2YPredictor,
    MaskedPredictorConfig,
    MaskedVectorX2YPredictor,
    PointwisePredictorConfig,
    PointwiseX2YPredictor,
    PredictorConfig,
)

from .arguments import parse_args, parse_ints, parse_strings
from .metrics import (
    dimension_balanced_proxy_score,
    evaluate,
)
from .runtime import (
    append_jsonl,
    atomic_json,
    autocast_context,
    configure_logging,
    seed_everything,
)

FORMAT = "history_pom_independent_current_x2y_offline_v1"


def run(args: argparse.Namespace, out_dir: Path, logger: logging.Logger) -> dict[str, object]:
    seed_everything(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    manifest_path = Path(args.manifest).resolve()
    manifest = load_manifest(manifest_path)
    dimensions = parse_ints(args.dimensions)
    teachers = parse_strings(args.teachers)
    train_functions = parse_ints(args.train_functions)
    val_functions = parse_ints(args.val_functions)
    test_functions = parse_ints(args.test_functions)
    function_sets = [set(train_functions), set(val_functions), set(test_functions)]
    if args.split_mode == "function" and any(
        left.intersection(right)
        for i, left in enumerate(function_sets)
        for right in function_sets[i + 1 :]
    ):
        raise ValueError("train/validation/test functions must be disjoint")
    if args.split_mode == "instance" and not (
        set(train_functions) == set(val_functions) == set(test_functions)
    ):
        raise ValueError("instance split requires the same functions in all splits")

    split_metadata = {
        "train": train_functions,
        "validation": val_functions,
        "test": test_functions,
    }
    offsets = (
        {
            "train": 0,
            "validation": args.runs_per_group,
            "test": 2 * args.runs_per_group,
        }
        if args.split_mode == "instance"
        else {"train": 0, "validation": 0, "test": 0}
    )
    selected = {
        name: select_runs(
            manifest,
            functions=functions,
            dimensions=dimensions,
            teachers=teachers,
            runs_per_group=args.runs_per_group,
            run_offset=offsets[name],
            require_complete_teacher_grid=not args.allow_missing_teacher_groups,
        )
        for name, functions in split_metadata.items()
    }
    run_keys = {
        name: {(run.path, run.storage_member) for run in runs} for name, runs in selected.items()
    }
    if any(
        left.intersection(right)
        for i, left in enumerate(run_keys.values())
        for right in tuple(run_keys.values())[i + 1 :]
    ):
        raise AssertionError("trajectory leakage across train/validation/test splits")
    logger.info(
        "loading trajectory splits train=%d validation=%d test=%d",
        len(selected["train"]),
        len(selected["validation"]),
        len(selected["test"]),
    )
    load_started = time.monotonic()
    loaded = {name: load_runs(runs) for name, runs in selected.items()}
    load_seconds = time.monotonic() - load_started
    logger.info("loaded trajectories in %.2fs", load_seconds)

    if args.architecture == "pointwise_set_mlp":
        model_config = PointwisePredictorConfig(
            coordinate_hidden=args.coordinate_hidden,
            head_hidden=args.pointwise_head_hidden,
        )
        model = PointwiseX2YPredictor(model_config).to(device)
    elif args.architecture == "population_transformer":
        model_config = PredictorConfig(
            coordinate_hidden=args.coordinate_hidden,
            d_model=args.d_model,
            n_heads=args.n_heads,
            n_blocks=args.n_blocks,
            ff_multiplier=args.ff_multiplier,
        )
        model = CurrentPopulationX2YPredictor(model_config).to(device)
    else:
        model_config = MaskedPredictorConfig(
            max_dimension=args.max_dimension,
            d_model=args.d_model,
            n_heads=args.n_heads,
            n_blocks=args.n_blocks,
            ff_multiplier=args.ff_multiplier,
            adapter_rank=args.adapter_rank,
            shared_coordinate_hidden=args.shared_coordinate_hidden,
            masked_gate_init=args.masked_gate_init,
        )
        model = MaskedVectorX2YPredictor(model_config).to(device)
    optimizer = AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    sampler = RandomGenerationSampler(
        loaded["train"], history_length=args.history_length, seed=args.seed + 1
    )
    logger.info("predictor parameters=%d device=%s", model.parameter_count, device)

    config_payload: dict[str, object] = {
        "format": FORMAT,
        "architecture": args.architecture,
        "arguments": vars(args),
        "manifest": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "model_config": model.config_dict(),
        "model_parameters": model.parameter_count,
        "split_functions": split_metadata,
        "split_mode": args.split_mode,
        "split_run_offsets": offsets,
        "selected_runs": {name: len(runs) for name, runs in selected.items()},
        "branch_contract": {
            "forward_input": "current_x only",
            "forward_output": "standardized current_y",
            "shared_policy_parameters": 0,
            "feeds_candidate_generation": False,
            "online_learning": False,
            "training_label_normalizer": f"previous {args.history_length} generations",
            "evaluation_label_normalizer": "all previous test-trajectory generations",
        },
    }
    atomic_json(out_dir / "config.json", config_payload)
    history_path = out_dir / "history.jsonl"
    checkpoint_path = out_dir / "predictor_best.pt"

    initial_validation = evaluate(
        model,
        loaded["validation"],
        device=device,
        amp_dtype=args.amp_dtype,
        history_length=args.history_length,
        generation_stride=args.eval_generation_stride,
        generation_batch_size=args.eval_generation_batch_size,
    )
    append_jsonl(
        history_path,
        {"event": "validation", "step": 0, "metrics": initial_validation},
    )
    best_checkpoint_score = dimension_balanced_proxy_score(initial_validation)
    torch.save(
        {"format": FORMAT, "step": 0, "model": model.state_dict(), "config": config_payload},
        checkpoint_path,
    )
    logger.info("step=0 validation=%s", json.dumps(initial_validation["overall"], sort_keys=True))

    training_started = time.monotonic()
    interval_started = training_started
    interval_points = 0
    last_train_metrics: dict[str, float] = {}
    for step in range(1, args.max_steps + 1):
        model.train()
        batch = sampler.sample(args.generation_batch_size)
        current_x = torch.from_numpy(batch.x).to(device=device)
        unclipped_target = torch.from_numpy(batch.z).to(device=device)
        target = unclipped_target.clamp(min=-args.target_clip, max=args.target_clip)
        optimizer.zero_grad(set_to_none=True)
        with autocast_context(device, args.amp_dtype):
            prediction = model(current_x)
            regression_loss = torch.nn.functional.smooth_l1_loss(
                prediction.float(), target.float(), beta=0.5
            )
            ranking_loss = pairwise_ranking_loss(prediction.float(), target.float())
            elite_loss = elite_ranking_loss(prediction.float(), target.float(), args.elite_k)
            loss = (
                regression_loss
                + args.ranking_weight * ranking_loss
                + args.elite_ranking_weight * elite_loss
            )
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite training loss at step {step}")
        loss.backward()
        gradient_norm = nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        if not torch.isfinite(gradient_norm):
            raise FloatingPointError(f"non-finite gradient norm at step {step}")
        optimizer.step()
        interval_points += int(target.numel())
        last_train_metrics = {
            "loss": float(loss.detach().item()),
            "regression_loss": float(regression_loss.detach().item()),
            "ranking_loss": float(ranking_loss.detach().item()),
            "elite_ranking_loss": float(elite_loss.detach().item()),
            "gradient_norm": float(gradient_norm.detach().item()),
        }
        if step % args.log_every == 0 or step == args.max_steps:
            now = time.monotonic()
            points_per_second = interval_points / max(now - interval_started, 1.0e-9)
            event = {
                "event": "train",
                "step": step,
                **last_train_metrics,
                "points_per_second": points_per_second,
            }
            append_jsonl(history_path, event)
            logger.info("step=%d train=%s", step, json.dumps(event, sort_keys=True))
            interval_started = now
            interval_points = 0
        if step % args.eval_every == 0 or step == args.max_steps:
            validation = evaluate(
                model,
                loaded["validation"],
                device=device,
                amp_dtype=args.amp_dtype,
                history_length=args.history_length,
                generation_stride=args.eval_generation_stride,
                generation_batch_size=args.eval_generation_batch_size,
            )
            append_jsonl(
                history_path,
                {"event": "validation", "step": step, "metrics": validation},
            )
            checkpoint_score = dimension_balanced_proxy_score(validation)
            logger.info(
                "step=%d validation=%s", step, json.dumps(validation["overall"], sort_keys=True)
            )
            if checkpoint_score > best_checkpoint_score:
                best_checkpoint_score = checkpoint_score
                torch.save(
                    {
                        "format": FORMAT,
                        "step": step,
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "config": config_payload,
                        "validation": validation,
                    },
                    checkpoint_path,
                )

    training_seconds = time.monotonic() - training_started
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    final_validation = evaluate(
        model,
        loaded["validation"],
        device=device,
        amp_dtype=args.amp_dtype,
        history_length=args.history_length,
        generation_stride=args.eval_generation_stride,
        generation_batch_size=args.eval_generation_batch_size,
    )
    final_test = evaluate(
        model,
        loaded["test"],
        device=device,
        amp_dtype=args.amp_dtype,
        history_length=args.history_length,
        generation_stride=args.eval_generation_stride,
        generation_batch_size=args.eval_generation_batch_size,
    )
    dimension_proxy_scores = [
        dimension_balanced_proxy_score({"by_dimension": {dim: metrics}})
        for dim, metrics in final_test["by_dimension"].items()
    ]
    test_overall = final_test["overall"]
    positive_gate = bool(
        float(test_overall["spearman"]) > 0.0
        and float(test_overall["top5_recall"]) > 0.05
        and float(np.median(dimension_proxy_scores)) > 0.0
    )
    summary: dict[str, object] = {
        "format": FORMAT,
        "status": "complete",
        "best_step": int(checkpoint["step"]),
        "checkpoint_selection": {
            "metric": "dimension_balanced_proxy_score",
            "validation_score": dimension_balanced_proxy_score(final_validation),
            "formula": ("mean_D[0.50*(top5-0.05)/0.95 + 0.25*(top10-0.10)/0.90 + 0.25*spearman]"),
        },
        "positive_gate": positive_gate,
        "positive_gate_definition": (
            "TF5 test overall Spearman > 0, top5 recall > random 0.05, "
            "and median per-dimension proxy score > 0"
        ),
        "validation": final_validation,
        "test": final_test,
        "load_seconds": load_seconds,
        "training_seconds": training_seconds,
        "last_train_metrics": last_train_metrics,
        "model_state_audit": {
            "masked_gate_sigmoid": (
                float(model.masked_gate.detach().float().sigmoid().item())
                if getattr(model, "masked_gate", None) is not None
                else None
            ),
        },
        "checkpoint": str(checkpoint_path),
    }
    atomic_json(out_dir / "summary.json", summary)
    return summary


def main() -> None:
    args = parse_args()
    if args.max_steps < 1 or args.eval_every < 1 or args.log_every < 1:
        raise ValueError("step and logging intervals must be positive")
    if not 1 <= args.elite_k < 100:
        raise ValueError("elite-k must be in [1,99] for population size 100")
    if args.ranking_weight < 0.0 or args.elite_ranking_weight < 0.0:
        raise ValueError("ranking loss weights must be non-negative")
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=False)
    (out_dir / "pid").write_text(f"{os.getpid()}\n", encoding="utf-8")
    logger = configure_logging(out_dir)
    started_at = time.time()
    atomic_json(
        out_dir / "status.json",
        {"status": "running", "pid": os.getpid(), "started_at_unix": started_at},
    )
    (out_dir / "status").write_text("running\n", encoding="utf-8")
    try:
        summary = run(args, out_dir, logger)
    except BaseException as error:
        atomic_json(
            out_dir / "status.json",
            {
                "status": "failed",
                "pid": os.getpid(),
                "started_at_unix": started_at,
                "ended_at_unix": time.time(),
                "error_type": type(error).__name__,
                "error": str(error),
            },
        )
        logger.exception("experiment failed")
        (out_dir / "status").write_text("failed\n", encoding="utf-8")
        raise
    atomic_json(
        out_dir / "status.json",
        {
            "status": "complete",
            "pid": os.getpid(),
            "started_at_unix": started_at,
            "ended_at_unix": time.time(),
            "positive_gate": summary["positive_gate"],
        },
    )
    (out_dir / "status").write_text("complete\n", encoding="utf-8")
    logger.info("experiment complete positive_gate=%s", summary["positive_gate"])


if __name__ == "__main__":
    main()
