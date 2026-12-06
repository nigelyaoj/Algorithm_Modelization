from __future__ import annotations

import contextlib
import json
import math
import os
import time
from collections import defaultdict
from functools import partial
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import AdamW
from torch.utils.data import DataLoader

from a2m.data.supervision_dataset import (
    GTDESupervisionWindowDataset,
    ProblemBlockBatchSampler,
    collate_supervision_windows,
)
from a2m.history.manifest import load_manifest
from a2m.io import sha256_file
from a2m.policy.history_mutation import (
    HistoryTransformerMutation,
)
from a2m.training.memory import enable_activation_checkpointing

from .architecture import supervised_model_config
from .arguments import parse_args, parse_dimensions
from .objective import compute_supervision_loss
from .runtime import (
    CHECKPOINT_FORMAT,
    amp_context,
    learning_rate_scale,
    reduce_metrics,
    save_checkpoint,
    seed_all,
)


def main() -> None:
    if os.environ.get("A2M_MEMORY_EFFICIENT") == "1":
        enable_activation_checkpointing()
    args = parse_args()
    if (
        args.per_gpu_batch < 1
        or args.gradient_accumulation_steps < 1
        or args.model_dim < 1
        or args.epochs != 1
    ):
        raise ValueError("batch/model_dim must be positive and each phase is exactly one epoch")
    if args.candidate_loss_weight < 0.0:
        raise ValueError("candidate-loss-weight must be non-negative")
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    distributed = world_size > 1
    if distributed:
        device = torch.device("cuda", local_rank)
        torch.cuda.set_device(local_rank)
        dist.init_process_group("nccl", device_id=device)
    else:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    is_main = rank == 0
    seed_all(args.seed)

    train_path = Path(args.train_manifest).resolve()
    val_path = Path(args.val_manifest).resolve() if args.val_manifest else None
    train_manifest = load_manifest(train_path)
    val_manifest = load_manifest(val_path) if val_path is not None else None
    if train_manifest.split != "train":
        raise ValueError("training manifest split must be train")
    if val_manifest is not None and val_manifest.split != "val":
        raise ValueError("validation manifest split must be val")
    if train_manifest.history_length != 5 or (
        val_manifest is not None and val_manifest.history_length != 5
    ):
        raise ValueError("history supervision is locked to K=5")
    all_runs = (
        train_manifest.runs if val_manifest is None else (*train_manifest.runs, *val_manifest.runs)
    )
    max_dim = max(run.dim for run in all_runs)
    if max_dim > args.model_dim:
        raise ValueError(f"manifest D{max_dim} exceeds model_dim={args.model_dim}")

    expected_dimensions = set(parse_dimensions(args.expected_dimensions))
    train_dimensions = {run.dim for run in train_manifest.runs}
    val_dimensions = (
        {run.dim for run in val_manifest.runs} if val_manifest is not None else expected_dimensions
    )
    if train_dimensions != expected_dimensions or val_dimensions != expected_dimensions:
        raise ValueError(
            "joint pretraining manifest dimension coverage mismatch; "
            f"train={sorted(train_dimensions)} val={sorted(val_dimensions)}"
        )
    expected_repeats = tuple(
        sorted({int(item.strip()) for item in args.expected_repeats.split(",") if item.strip()})
    )
    expected_teachers = {item.strip() for item in args.expected_teachers.split(",") if item.strip()}
    supported_teachers = {
        "gtde150",
        "gp_logei_ga",
        "projected_lion",
    }
    if expected_repeats != (0,):
        raise ValueError("this pretraining protocol is locked to teacher repeat R0")
    if not expected_teachers or not expected_teachers.issubset(supported_teachers):
        raise ValueError(f"expected teachers must be a non-empty subset of {supported_teachers}")
    if not args.allow_teacher_subset and expected_teachers != supported_teachers:
        raise ValueError("this pretraining protocol is locked to all three R0 teachers")
    manifests_to_validate = (
        (train_manifest, val_manifest) if val_manifest is not None else (train_manifest,)
    )
    for manifest in manifests_to_validate:
        counts: dict[int, int] = defaultdict(int)
        repeats: dict[tuple[int, int, int], set[int]] = defaultdict(set)
        teachers: dict[tuple[int, int, int], set[str]] = defaultdict(set)
        for run in manifest.runs:
            counts[run.dim] += 1
            repeats[(run.dim, run.function_id, run.instance_id)].add(run.repeat_id)
            teachers[(run.dim, run.function_id, run.instance_id)].add(run.teacher)
        if len(set(counts.values())) != 1:
            raise ValueError(f"dimension run counts are imbalanced: {dict(counts)}")
        malformed = [
            key
            for key, values in repeats.items()
            if values != set(expected_repeats) or teachers[key] != expected_teachers
        ]
        if malformed:
            raise ValueError(
                f"task {malformed[0]} does not contain the declared R0 teachers "
                f"{sorted(expected_teachers)}"
            )

    model_config = supervised_model_config(
        model_profile=args.model_profile,
        model_dim=args.model_dim,
        residual_operator=args.residual_operator,
    )
    base_model = HistoryTransformerMutation(model_config).to(device)
    optimizer = AdamW(
        base_model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    global_step = 0
    resume_phase_batch = 0
    completed_manifests: list[dict[str, str]] = []
    if args.initialize_model and args.resume:
        raise ValueError("initialize-model and resume are mutually exclusive")
    if args.initialize_model:
        initial = torch.load(args.initialize_model, map_location="cpu")
        if initial.get("model_config") != base_model.config_dict():
            raise ValueError("initial checkpoint model config differs")
        base_model.load_state_dict(initial["model"])
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu")
        if checkpoint.get("format") != CHECKPOINT_FORMAT:
            raise ValueError("unsupported supervised resume checkpoint")
        if checkpoint.get("model_config") != base_model.config_dict():
            raise ValueError("resume model config differs")
        base_model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        global_step = int(checkpoint["global_step"])
        resume_phase_batch = int(checkpoint.get("phase_batch", 0))
        completed_manifests = list(checkpoint.get("completed_manifests", []))

    train_digest = sha256_file(train_path)
    val_digest = sha256_file(val_path) if val_path is not None else ""
    if args.resume:
        if checkpoint.get("train_manifest_sha256") != train_digest:
            raise ValueError("resume checkpoint train manifest digest differs")
        if checkpoint.get("val_manifest_sha256") != val_digest:
            raise ValueError("resume checkpoint val manifest digest differs")
    if train_digest in {item["sha256"] for item in completed_manifests}:
        raise ValueError("this frozen training manifest was already completed")
    out_dir = Path(args.out_dir).resolve()
    if is_main:
        if not args.resume and out_dir.exists() and any(out_dir.iterdir()):
            raise FileExistsError(f"refusing non-empty output directory: {out_dir}")
        out_dir.mkdir(parents=True, exist_ok=True)
        config = {
            "format": CHECKPOINT_FORMAT,
            "model_config": base_model.config_dict(),
            "model_parameters": base_model.parameter_count,
            "train_manifest": str(train_path),
            "train_manifest_sha256": train_digest,
            "val_manifest": str(val_path) if val_path is not None else None,
            "val_manifest_sha256": val_digest,
            "train_runs": len(train_manifest.runs),
            "train_windows": train_manifest.num_windows,
            "world_size": world_size,
            "micro_batch_size_per_gpu": args.per_gpu_batch,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "global_batch_size": (
                args.per_gpu_batch * world_size * args.gradient_accumulation_steps
            ),
            "training_config": vars(args),
            "supervision_contract": {
                "operator": ("V=(I+S)@X=X+S@X" if args.residual_operator else "V=S@X"),
                "crossover_in_model": True,
                "target": (
                    "S@X matches the teacher transition delta"
                    if args.residual_operator
                    else "S@X-X matches the teacher transition delta"
                ),
                "loss_mask": f"{args.supervision_mask} & true_dim & ~bound_repair",
                "loss_reduction": "SmoothL1(beta=0.02), coordinate mean per row, row mean",
                "candidate_loss_weight": args.candidate_loss_weight,
                "teacher_runs": f"{'+'.join(sorted(expected_teachers))}, R0 only",
                "ELA": False,
            },
        }
        config_path = out_dir / "config.json"
        if args.resume:
            if not config_path.is_file():
                raise FileNotFoundError("resume output is missing config.json")
            existing = json.loads(config_path.read_text(encoding="utf-8"))
            if existing.get("train_manifest_sha256") != train_digest:
                raise ValueError("resume output config has a different train manifest")
        else:
            config_path.write_text(json.dumps(config, indent=2, sort_keys=True), encoding="utf-8")
    if distributed:
        dist.barrier()

    def make_loader(
        manifest: object, *, shuffle: bool
    ) -> tuple[DataLoader, ProblemBlockBatchSampler]:
        dataset = GTDESupervisionWindowDataset(manifest, cache_problems=args.cache_problems)
        sampler = ProblemBlockBatchSampler(
            dataset,
            batch_size=args.per_gpu_batch,
            seed=args.seed + (0 if shuffle else 17),
            rank=rank,
            world_size=world_size,
            shuffle=shuffle,
            balance_dimensions=True,
            expected_repeats=expected_repeats,
        )
        loader = DataLoader(
            dataset,
            batch_sampler=sampler,
            num_workers=args.num_workers,
            persistent_workers=args.num_workers > 0,
            pin_memory=device.type == "cuda",
            collate_fn=partial(
                collate_supervision_windows,
                model_dim=args.model_dim,
            ),
        )
        return loader, sampler

    train_loader, train_sampler = make_loader(train_manifest, shuffle=True)
    val_loader: DataLoader | None = None
    val_sampler: ProblemBlockBatchSampler | None = None
    if val_manifest is not None:
        val_loader, val_sampler = make_loader(val_manifest, shuffle=False)
    model: nn.Module = (
        DDP(base_model, device_ids=[local_rank], broadcast_buffers=False)
        if distributed
        else base_model
    )
    seed_all(args.seed + rank * 1_000_003)
    total_phase_batches = len(train_sampler)
    if args.max_train_batches:
        total_phase_batches = min(total_phase_batches, args.max_train_batches)
    accumulation_steps = args.gradient_accumulation_steps
    total_optimizer_steps = math.ceil(total_phase_batches / accumulation_steps)
    if resume_phase_batch > total_phase_batches:
        raise ValueError(
            f"resume phase_batch={resume_phase_batch} exceeds total={total_phase_batches}"
        )
    effective_warmup = min(args.warmup_steps, max(total_optimizer_steps - 1, 0))
    train_sampler.set_start_batch(resume_phase_batch)
    snapshot_steps = {
        max(1, math.ceil(total_optimizer_steps * fraction)): fraction
        for fraction in (0.25, 0.5, 0.75, 1.0)
    }
    if is_main:
        print(
            f"parameters={base_model.parameter_count:,} world={world_size} "
            f"micro_batch_per_gpu={args.per_gpu_batch} "
            f"accumulation={accumulation_steps} "
            f"effective_global_batch={args.per_gpu_batch * world_size * accumulation_steps} "
            f"train_runs={len(train_manifest.runs)} windows={train_manifest.num_windows}",
            flush=True,
        )

    history: list[dict[str, object]] = []
    for epoch in range(args.epochs):
        train_sampler.set_epoch(epoch)
        model.train()
        sums: dict[str, float] = defaultdict(float)
        batch_count = 0
        started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        for resumed_batch_index, cpu_batch in enumerate(train_loader):
            phase_batch_index = resume_phase_batch + resumed_batch_index
            if phase_batch_index >= total_phase_batches:
                break
            batch = {key: value.to(device, non_blocking=True) for key, value in cpu_batch.items()}
            accumulation_index = phase_batch_index % accumulation_steps
            group_start = phase_batch_index - accumulation_index
            group_end = min(group_start + accumulation_steps, total_phase_batches)
            is_optimizer_step = phase_batch_index + 1 == group_end
            remaining_samples = max(
                train_sampler.rank_window_count - group_start * args.per_gpu_batch,
                0,
            )
            group_sample_count = min(
                (group_end - group_start) * args.per_gpu_batch,
                remaining_samples,
            )
            micro_batch_size = int(batch["history_x"].shape[0])
            if group_sample_count < 1 or micro_batch_size < 1:
                raise RuntimeError("empty gradient-accumulation group")
            lr_scale = learning_rate_scale(
                global_step,
                total_steps=total_optimizer_steps,
                warmup_steps=effective_warmup,
                min_lr_ratio=args.min_lr_ratio,
            )
            current_lr = args.learning_rate * lr_scale
            for group in optimizer.param_groups:
                group["lr"] = current_lr
            sync_context = (
                model.no_sync()
                if distributed and not is_optimizer_step
                else contextlib.nullcontext()
            )
            with sync_context:
                with amp_context(device, args.amp_dtype):
                    prediction = model(
                        history_x=batch["history_x"],
                        history_y=batch["history_y"],
                        true_dim=batch["true_dim"],
                    )
                    loss, metrics = compute_supervision_loss(
                        prediction=prediction,
                        batch=batch,
                        model_dim=args.model_dim,
                        mask_policy=args.supervision_mask,
                        candidate_loss_weight=args.candidate_loss_weight,
                    )
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError(f"non-finite loss at step={global_step}")
            scaled_loss = loss * (micro_batch_size / group_sample_count)
            scaled_loss.backward()
            grad_norm = torch.zeros((), device=device)
            if is_optimizer_step:
                grad_norm = torch.nn.utils.clip_grad_norm_(base_model.parameters(), args.grad_clip)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
            batch_count += 1
            for name, value in metrics.items():
                sums[name] += float(value)
            if is_optimizer_step:
                sums["grad_norm"] += float(grad_norm) * (group_end - group_start)
            if (
                is_main
                and is_optimizer_step
                and args.log_every
                and global_step % args.log_every == 0
            ):
                elapsed = time.perf_counter() - started
                print(
                    f"step={global_step} phase_batch={phase_batch_index + 1}/{total_phase_batches} "
                    f"loss={float(metrics['loss']):.6f} mae={float(metrics['mae']):.6f} "
                    f"accepted={float(metrics['accepted_fraction']):.3f} "
                    f"grad={float(grad_norm):.4f} lr={current_lr:.3e} elapsed={elapsed:.1f}s",
                    flush=True,
                )
            if (
                is_main
                and is_optimizer_step
                and args.checkpoint_every
                and global_step % args.checkpoint_every == 0
            ):
                save_checkpoint(
                    out_dir / "last.pt",
                    model=base_model,
                    optimizer=optimizer,
                    args=args,
                    global_step=global_step,
                    phase_batch=phase_batch_index + 1,
                    train_manifest_sha256=train_digest,
                    val_manifest_sha256=val_digest,
                    completed_manifests=completed_manifests,
                )
            if is_main and is_optimizer_step and global_step in snapshot_steps:
                fraction = snapshot_steps[global_step]
                save_checkpoint(
                    out_dir / f"checkpoint_fraction_{fraction:.2f}.pt",
                    model=base_model,
                    optimizer=optimizer,
                    args=args,
                    global_step=global_step,
                    phase_batch=phase_batch_index + 1,
                    train_manifest_sha256=train_digest,
                    val_manifest_sha256=val_digest,
                    completed_manifests=completed_manifests,
                )
        train_metrics = reduce_metrics(sums, batch_count, device=device, distributed=distributed)

        val_metrics: dict[str, float] | None = None
        if val_loader is not None and val_sampler is not None:
            val_sampler.set_epoch(epoch)
            model.eval()
            val_sums: dict[str, float] = defaultdict(float)
            val_batches = 0
            with torch.no_grad():
                for batch_index, cpu_batch in enumerate(val_loader):
                    if args.max_val_batches and batch_index >= args.max_val_batches:
                        break
                    batch = {
                        key: value.to(device, non_blocking=True) for key, value in cpu_batch.items()
                    }
                    with amp_context(device, args.amp_dtype):
                        prediction = model(
                            history_x=batch["history_x"],
                            history_y=batch["history_y"],
                            true_dim=batch["true_dim"],
                        )
                        _, metrics = compute_supervision_loss(
                            prediction=prediction,
                            batch=batch,
                            model_dim=args.model_dim,
                            mask_policy=args.supervision_mask,
                            candidate_loss_weight=args.candidate_loss_weight,
                        )
                    val_batches += 1
                    for name, value in metrics.items():
                        val_sums[name] += float(value)
            val_metrics = reduce_metrics(
                val_sums, val_batches, device=device, distributed=distributed
            )
        record = {
            "epoch": epoch + 1,
            "global_step": global_step,
            "train": train_metrics,
            "val": val_metrics,
            "elapsed_seconds": time.perf_counter() - started,
        }
        history.append(record)

    completed_manifests.append({"path": str(train_path), "sha256": train_digest})
    peak_allocated_gib = 0.0
    peak_reserved_gib = 0.0
    if device.type == "cuda":
        peaks = torch.tensor(
            [torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()],
            dtype=torch.float64,
            device=device,
        )
        if distributed:
            dist.all_reduce(peaks, op=dist.ReduceOp.MAX)
        peak_allocated_gib = float(peaks[0].item() / 2**30)
        peak_reserved_gib = float(peaks[1].item() / 2**30)
    if is_main:
        save_checkpoint(
            out_dir / "last.pt",
            model=base_model,
            optimizer=optimizer,
            args=args,
            global_step=global_step,
            phase_batch=total_phase_batches,
            train_manifest_sha256=train_digest,
            val_manifest_sha256=val_digest,
            completed_manifests=completed_manifests,
        )
        (out_dir / "history.json").write_text(
            json.dumps(history, indent=2, sort_keys=True), encoding="utf-8"
        )
        summary = {
            "status": "complete",
            "global_step": global_step,
            "completed_manifests": completed_manifests,
            "train": history[-1]["train"],
            "val": history[-1]["val"],
            "selection_policy": (
                "final one-epoch checkpoint; all trajectories used for training"
                if val_manifest is None
                else "final one-epoch checkpoint with held-out validation metrics"
            ),
            "elapsed_seconds": history[-1]["elapsed_seconds"],
            "peak_gpu_allocated_gib": peak_allocated_gib,
            "peak_gpu_reserved_gib": peak_reserved_gib,
        }
        (out_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
        )
        print(json.dumps(summary, sort_keys=True), flush=True)
    if distributed:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
