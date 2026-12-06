from __future__ import annotations

import json
import math
import os
import random
import time
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from a2m.data.mixed_variable import (
    MIXED_INTEGER_MODE,
    MixedIntegerTorchProblem,
)
from a2m.io import sha256_file
from a2m.policy.history_mutation import (
    HistoryMutationConfig,
    HistoryTransformerMutation,
)
from a2m.policy.model import (
    one_to_one_greedy_selection,
    pom_metagbt_loss,
)
from a2m.training.pretrain.runtime import (
    CHECKPOINT_FORMAT as SUPERVISED_CHECKPOINT_FORMAT,
)

from .arguments import (
    parse_args,
    parse_dimension_loss_weights,
    parse_dimensions,
    parse_function_ids,
)
from .initialization import (
    capture_operator_head_state,
    load_shared_weights_with_fresh_crossover,
    normalized_model_config,
    restore_operator_head_state,
    validate_residual_initialization_config,
    validate_shared_initialization_config,
)
from .runtime import (
    CHECKPOINT_FORMAT,
    OPERATOR_HEAD_STATE_KEYS,
    local_tasks_per_function,
    save_checkpoint,
    write_history,
)


def main() -> None:
    args = parse_args()
    dimensions = parse_dimensions(args.dimensions)
    dimension_loss_weights = parse_dimension_loss_weights(
        args.dimension_loss_weights,
        dimensions=dimensions,
    )
    if (
        min(
            args.population_size,
            args.history_length,
            args.outer_epochs,
            args.inner_generations,
            args.global_tasks_per_function,
        )
        < 1
    ):
        raise ValueError("dimension, population, history and training counts must be positive")
    if args.learning_rate <= 0.0 or not math.isfinite(args.learning_rate):
        raise ValueError("learning rate must be finite and positive")

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        device = torch.device("cuda", local_rank)
        torch.cuda.set_device(local_rank)
        dist.init_process_group("nccl", device_id=device)
    else:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    is_main = rank == 0

    from a2m.problems.differentiable import (
        MetaTrainingProblem,
        sample_initial_population,
        sample_task_batch,
    )

    function_ids = parse_function_ids(args.functions)
    local_task_count = local_tasks_per_function(
        args.global_tasks_per_function,
        rank=rank,
        world_size=world_size,
    )
    global_state_count_per_dimension = args.global_tasks_per_function * len(function_ids)
    global_state_count = global_state_count_per_dimension * len(dimensions)
    if local_task_count < 1:
        raise ValueError("world size exceeds global tasks per function")

    random.seed(args.seed)
    np.random.seed(args.seed % (2**32 - 1))
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    model_config = HistoryMutationConfig(
        history_length=args.history_length,
        population_size=args.population_size,
        d_model=args.d_model,
        n_heads=args.n_heads,
        encoder_blocks=args.encoder_blocks,
        decoder_blocks=args.decoder_blocks,
        ff_multiplier=args.ff_multiplier,
        dropout=args.dropout,
        operator_attention_heads=args.operator_attention_heads,
        operator_attention_head_dim=args.operator_attention_head_dim,
        operator_qk_activation=args.operator_qk_activation,
        mutation_mask_keep_probability=args.mutation_mask_keep_probability,
        residual_operator=args.residual_operator,
        history_alignment=args.history_alignment,
        fitness_feature_style=args.fitness_feature_style,
        use_population_position_embedding=(args.use_population_position_embedding),
        use_population_geometry_features=(args.use_population_geometry_features),
        use_population_coordinate_features=(args.use_population_coordinate_features),
        use_population_coordinate_set_features=(args.use_population_coordinate_set_features),
        coordinate_feature_dim=args.coordinate_feature_dim,
        coordinate_feature_gate_init=args.coordinate_feature_gate_init,
        coordinate_set_hidden_dim=args.coordinate_set_hidden_dim,
        coordinate_set_feature_clip=args.coordinate_set_feature_clip,
        coordinate_set_use_fusion_gate=args.coordinate_set_fusion_gate,
        coordinate_set_gate_init=args.coordinate_set_gate_init,
        fixed_crossover_probability=args.fixed_crossover_probability,
        learned_crossover=args.learned_crossover,
        crossover_hidden_dim=args.crossover_hidden_dim,
        gumbel_temperature=args.gumbel_temperature,
    )
    model = HistoryTransformerMutation(model_config).to(device)
    scratch_operator_head = capture_operator_head_state(model)
    initialization: dict[str, object] = {
        "kind": "random",
        "optimizer": "fresh Adam",
    }
    if args.initialize_model:
        initialize_path = Path(args.initialize_model).expanduser().resolve()
        initial = torch.load(initialize_path, map_location="cpu", weights_only=False)
        if initial.get("format") != SUPERVISED_CHECKPOINT_FORMAT:
            raise ValueError(
                "--initialize-model must be a supervised History-POM X-mask checkpoint"
            )
        initial_config = initial.get("model_config")
        if not isinstance(initial_config, dict):
            raise ValueError("initial checkpoint is missing model_config")
        normalized_initial_config = normalized_model_config(initial_config)
        if args.initialize_fresh_learned_crossover:
            if not args.learned_crossover:
                raise ValueError(
                    "--initialize-fresh-learned-crossover requires --learned-crossover"
                )
            validate_shared_initialization_config(
                source=normalized_initial_config,
                target=asdict(model_config),
            )
            missing_state_keys = load_shared_weights_with_fresh_crossover(
                model,
                initial["model"],
            )
        else:
            if args.residual_operator:
                validate_residual_initialization_config(
                    source=normalized_initial_config,
                    target=asdict(model_config),
                )
            elif normalized_initial_config != asdict(model_config):
                differing = sorted(
                    key
                    for key in set(normalized_initial_config) | set(asdict(model_config))
                    if normalized_initial_config.get(key) != asdict(model_config).get(key)
                )
                raise ValueError(
                    f"initial checkpoint model config differs from MetaGBT config: {differing}"
                )
            model.load_state_dict(initial["model"], strict=True)
            missing_state_keys = ()
        initialization = {
            "kind": "supervised_model_weights",
            "checkpoint": str(initialize_path),
            "checkpoint_sha256": sha256_file(initialize_path),
            "checkpoint_format": initial["format"],
            "checkpoint_global_step": int(initial["global_step"]),
            "optimizer": "fresh Adam; supervised optimizer state intentionally ignored",
        }
        if missing_state_keys:
            initialization["fresh_learned_crossover"] = {
                "state_keys": list(missing_state_keys),
                "source": "same-seed scratch model constructed before shared weights load",
                "supervision": "none; learned only by online MetaGBT",
            }
        if args.reset_operator_head_after_initialize:
            reset_parameter_count = restore_operator_head_state(model, scratch_operator_head)
            initialization["operator_head_reset"] = {
                "state_keys": list(OPERATOR_HEAD_STATE_KEYS),
                "parameter_count": reset_parameter_count,
                "source": (
                    "same-seed scratch model captured before supervised weights were loaded"
                ),
            }
    elif args.reset_operator_head_after_initialize:
        raise ValueError("--reset-operator-head-after-initialize requires --initialize-model")
    elif args.initialize_fresh_learned_crossover:
        raise ValueError("--initialize-fresh-learned-crossover requires --initialize-model")
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    policy: DDP | HistoryTransformerMutation = (
        DDP(model, device_ids=[local_rank], broadcast_buffers=False) if world_size > 1 else model
    )
    torch.manual_seed(args.seed + rank * 1_000_003)
    torch.cuda.manual_seed_all(args.seed + rank * 1_000_003)

    out_dir = Path(args.out_dir).expanduser().resolve()
    error = ""
    if is_main:
        if out_dir.exists() and any(out_dir.iterdir()):
            error = f"refusing to reuse non-empty output directory: {out_dir}"
        else:
            out_dir.mkdir(parents=True, exist_ok=True)
    if world_size > 1:
        errors = [error]
        dist.broadcast_object_list(errors, src=0)
        error = str(errors[0])
    if error:
        raise FileExistsError(error)

    if is_main:
        config = {
            "format": CHECKPOINT_FORMAT,
            "model_config": asdict(model_config),
            "model_parameters": model.parameter_count,
            "training_config": vars(args),
            "initialization": initialization,
            "world_size": world_size,
            "global_tasks_per_function": args.global_tasks_per_function,
            "training_dimensions": list(dimensions),
            "dimension_loss_weights": {str(dim): dimension_loss_weights[dim] for dim in dimensions},
            "joint_update": (
                "one optimizer step after accumulating MetaGBT gradients from every dimension"
            ),
            "local_tasks_per_function": [
                local_tasks_per_function(
                    args.global_tasks_per_function,
                    rank=item,
                    world_size=world_size,
                )
                for item in range(world_size)
            ],
            "operator": (
                "S=tanh(sum_h alpha_h Q_h K_h^T/sqrt(d_h)); V=(I+S)@X"
                if args.residual_operator
                else "S=tanh(sum_h alpha_h Q_h K_h^T/sqrt(d_h)); V=S@X"
            ),
            "feature_input": {
                "style": args.fitness_feature_style,
                "history_alignment": args.history_alignment,
                "population_position_embedding": (args.use_population_position_embedding),
                "population_geometry_features": (args.use_population_geometry_features),
                "population_coordinate_features": (args.use_population_coordinate_features),
                "population_coordinate_set_features": (args.use_population_coordinate_set_features),
                "coordinate_feature_dim": args.coordinate_feature_dim,
                "coordinate_feature_gate_init": (args.coordinate_feature_gate_init),
                "coordinate_set_hidden_dim": args.coordinate_set_hidden_dim,
                "coordinate_set_feature_clip": args.coordinate_set_feature_clip,
                "coordinate_set_use_fusion_gate": (args.coordinate_set_fusion_gate),
                "coordinate_set_gate_init": args.coordinate_set_gate_init,
                "coordinate_set_pooling": "mean_and_rms",
                "coordinate_set_fusion": (
                    "dynamic_per_token_per_channel_gate_then_concatenate_mlp"
                    if args.coordinate_set_fusion_gate
                    else "concatenate_then_mlp_no_gate"
                ),
            },
            "crossover": (
                {
                    "kind": "learned_cr_hard_gumbel",
                    "hidden_dim": args.crossover_hidden_dim,
                    "temperature": args.gumbel_temperature,
                    "channel_order": "official_release",
                }
                if args.learned_crossover
                else "none"
                if args.fixed_crossover_probability == 0.0
                else {
                    "kind": "fixed_random_coordinate_mask",
                    "mutation_coordinate_probability": (args.fixed_crossover_probability),
                    "resampling": "every generation/state/individual/coordinate",
                }
            ),
            "selection": "fixed one-to-one greedy",
            "variable_environment": {
                "mode": args.variable_mode,
                "integer_step": (1.0 if args.variable_mode == MIXED_INTEGER_MODE else None),
                "mixed_forward": (
                    "round deterministic function-specific coordinates"
                    if args.variable_mode == MIXED_INTEGER_MODE
                    else "inactive"
                ),
                "mixed_backward": (
                    "straight-through identity"
                    if args.variable_mode == MIXED_INTEGER_MODE
                    else "inactive"
                ),
                "optimizer_state_representation": "continuous",
            },
            "ela": False,
        }
        (out_dir / "config.json").write_text(
            json.dumps(config, indent=2, sort_keys=True), encoding="utf-8"
        )

    history_rows: list[dict[str, float | int]] = []
    global_update = 0
    started = time.perf_counter()
    autocast_enabled = args.amp_dtype == "bf16" and device.type == "cuda"
    dimension_weight_sum = sum(dimension_loss_weights.values())
    for outer_epoch in range(1, args.outer_epochs + 1):
        rollouts: dict[int, dict[str, object]] = {}
        for dim in dimensions:
            ids, omega, lower, upper = sample_task_batch(
                function_ids,
                local_task_count,
                dim,
                device,
            )
            base_problem = MetaTrainingProblem(ids, omega, lower, upper)
            problem = (
                MixedIntegerTorchProblem(base_problem)
                if args.variable_mode == MIXED_INTEGER_MODE
                else base_problem
            )
            initial_x = sample_initial_population(
                lower,
                upper,
                args.population_size,
                dim,
            )
            packed, initial_y = problem.calfitness(initial_x)
            current_x = packed[..., 1:].detach()
            current_y = initial_y[..., 0].detach()
            rollouts[dim] = {
                "problem": problem,
                "current_x": current_x,
                "current_y": current_y,
                "history_x": [current_x] * args.history_length,
                "history_y": [current_y] * args.history_length,
                "initial_best": current_y.min(dim=-1).values.sum(dtype=torch.float64),
                "epoch_loss_sum": torch.zeros((), dtype=torch.float64, device=device),
            }

        for generation in range(1, args.inner_generations + 1):
            global_update += 1
            optimizer.zero_grad(set_to_none=True)
            generation_metrics: list[torch.Tensor] = []
            for dim_index, dim in enumerate(dimensions):
                rollout = rollouts[dim]
                problem = rollout["problem"]
                history_x = rollout["history_x"]
                history_y = rollout["history_y"]
                sync_context = (
                    policy.no_sync()
                    if isinstance(policy, DDP) and dim_index < len(dimensions) - 1
                    else nullcontext()
                )
                with sync_context:
                    with torch.autocast(
                        device_type=device.type,
                        dtype=torch.bfloat16,
                        enabled=autocast_enabled,
                    ):
                        proposal = policy(
                            history_x=torch.stack(history_x, dim=1),
                            history_y=torch.stack(history_y, dim=1),
                            true_dim=torch.full(
                                (history_y[0].shape[0],),
                                dim,
                                dtype=torch.long,
                                device=device,
                            ),
                        )
                    candidate_x = problem.repair(proposal["candidate_x"].float())
                    candidate_packed, candidate_fitness = problem.calfitness(candidate_x)
                    selected_x, selected_y, accepted = one_to_one_greedy_selection(
                        proposal["parent_x"],
                        proposal["parent_y"],
                        candidate_packed[..., 1:],
                        candidate_fitness[..., 0],
                    )
                    per_state_loss, _ = pom_metagbt_loss(
                        parent_y=proposal["parent_y"],
                        selected_x=selected_x,
                        selected_y=selected_y,
                        diversity_weight=args.diversity_weight,
                        denominator_floor=args.denominator_floor,
                    )

                    loss = (
                        per_state_loss.sum()
                        * world_size
                        * dimension_loss_weights[dim]
                        / (global_state_count_per_dimension * dimension_weight_sum)
                    )
                    loss.backward()

                rollout["current_x"] = selected_x.detach()
                rollout["current_y"] = selected_y.detach()
                rollout["history_x"] = [*history_x[1:], rollout["current_x"]]
                rollout["history_y"] = [*history_y[1:], rollout["current_y"]]
                rollout["epoch_loss_sum"] += per_state_loss.detach().sum(dtype=torch.float64)
                generation_metrics.append(
                    torch.tensor(
                        [
                            float(per_state_loss.detach().sum()),
                            float(accepted.detach().sum()),
                            float(per_state_loss.numel()),
                            float(model_config.population_size * per_state_loss.numel()),
                            float(proposal["crossover_mask"].detach().sum()),
                            float(proposal["crossover_mask"].numel()),
                            float(proposal["crossover_rate"].detach().sum()),
                            float(proposal["crossover_rate"].numel()),
                        ],
                        dtype=torch.float64,
                        device=device,
                    )
                )

            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            if not torch.isfinite(grad_norm):
                raise FloatingPointError("history Transformer gradient is non-finite")
            optimizer.step()

            if generation % args.log_every_generations == 0 or generation == 1:
                metric_tensor = torch.stack(generation_metrics)
                grad_tensor = grad_norm.detach().to(dtype=torch.float64)
                if world_size > 1:
                    dist.all_reduce(metric_tensor)
                    dist.all_reduce(grad_tensor)
                if is_main:
                    dimension_text = " ".join(
                        "D%d_loss=%.3e_D%d_accept=%.4f_D%d_mut=%.4f_D%d_cr=%.4f"
                        % (
                            dim,
                            metric_tensor[index, 0].item() / metric_tensor[index, 2].item(),
                            dim,
                            metric_tensor[index, 1].item() / metric_tensor[index, 3].item(),
                            dim,
                            metric_tensor[index, 4].item() / metric_tensor[index, 5].item(),
                            dim,
                            metric_tensor[index, 6].item() / metric_tensor[index, 7].item(),
                        )
                        for index, dim in enumerate(dimensions)
                    )
                    print(
                        "outer=%d/%d gen=%d/%d update=%d grad=%.4f %s"
                        % (
                            outer_epoch,
                            args.outer_epochs,
                            generation,
                            args.inner_generations,
                            global_update,
                            grad_tensor.item() / world_size,
                            dimension_text,
                        ),
                        flush=True,
                    )

        totals = torch.stack(
            [
                torch.stack(
                    (
                        rollouts[dim]["initial_best"],
                        rollouts[dim]["current_y"].min(dim=-1).values.sum(dtype=torch.float64),
                        rollouts[dim]["epoch_loss_sum"],
                    )
                )
                for dim in dimensions
            ]
        )
        if world_size > 1:
            dist.all_reduce(totals)
        if is_main:
            row: dict[str, float | int] = {
                "outer_epoch": outer_epoch,
                "global_update": global_update,
                "loss_mean": float(
                    totals[:, 2].sum().item() / (global_state_count * args.inner_generations)
                ),
                "initial_best_mean": float(totals[:, 0].sum().item() / global_state_count),
                "final_best_mean": float(totals[:, 1].sum().item() / global_state_count),
                "elapsed_seconds": time.perf_counter() - started,
            }
            for index, dim in enumerate(dimensions):
                row[f"D{dim}_loss_mean"] = float(
                    totals[index, 2].item()
                    / (global_state_count_per_dimension * args.inner_generations)
                )
                row[f"D{dim}_initial_best_mean"] = float(
                    totals[index, 0].item() / global_state_count_per_dimension
                )
                row[f"D{dim}_final_best_mean"] = float(
                    totals[index, 1].item() / global_state_count_per_dimension
                )
            history_rows.append(row)
            write_history(out_dir / "history.tsv", history_rows)
            print(json.dumps(row, sort_keys=True), flush=True)
            if outer_epoch % args.save_every_outer == 0 or outer_epoch == args.outer_epochs:
                save_checkpoint(
                    out_dir / f"checkpoint_outer_{outer_epoch:04d}.pt",
                    model=model,
                    optimizer=optimizer,
                    model_config=model_config,
                    args=args,
                    outer_epoch=outer_epoch,
                    global_update=global_update,
                )

    if is_main:
        save_checkpoint(
            out_dir / "last.pt",
            model=model,
            optimizer=optimizer,
            model_config=model_config,
            args=args,
            outer_epoch=args.outer_epochs,
            global_update=global_update,
        )
        summary = {
            "format": CHECKPOINT_FORMAT,
            "status": "complete",
            "outer_epochs": args.outer_epochs,
            "global_updates": global_update,
            "elapsed_seconds": time.perf_counter() - started,
            "rank0_peak_cuda_memory_allocated_bytes": (
                int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
            ),
            "model_parameters": model.parameter_count,
            "initialization": initialization,
            "final_history": history_rows[-1],
        }
        (out_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
        )
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
