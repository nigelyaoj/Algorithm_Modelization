from __future__ import annotations

import contextlib
import math
import time
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.optim import AdamW

from a2m.surrogate.loss import elite_ranking_loss, pairwise_ranking_loss

from .acquisition import standardized_target
from .model import build_predictor

CHECKPOINT_FORMAT = "history_pom_independent_current_x2y_offline_v1"
ARCHITECTURE = "hybrid_masked_population_transformer"


def load_payload(checkpoint: Any) -> dict[str, object]:
    with checkpoint.open("rb") as handle:
        payload = torch.load(handle, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or payload.get("format") != CHECKPOINT_FORMAT:
        raise ValueError("A2M_eop X-to-Y checkpoint format is invalid")
    config = payload.get("config")
    state = payload.get("model")
    if not isinstance(config, dict) or not isinstance(state, dict):
        raise ValueError("A2M_eop X-to-Y checkpoint is incomplete")
    if config.get("architecture") != ARCHITECTURE:
        raise ValueError("A2M_eop X-to-Y checkpoint architecture is invalid")
    return payload


def predictor_from_payload(payload: dict[str, object]):
    experiment_config = dict(payload["config"])
    architecture = str(experiment_config["architecture"])
    model_config = dict(experiment_config["model_config"])
    previous_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float32)
        model = build_predictor(architecture, model_config)
    finally:
        torch.set_default_dtype(previous_dtype)
    model.load_state_dict(payload["model"], strict=True)
    return architecture, model


def select_finetune_parameters(model: nn.Module) -> list[nn.Parameter]:

    for parameter in model.parameters():
        parameter.requires_grad_(False)
    last_block = int(model.config.n_blocks) - 1
    penultimate_block = max(0, last_block - 1)
    prefixes = (
        "input_adapter",
        "input_mixer",
        "shared_projection",
        "shared_coordinate_encoder",
        "masked_gate",
        f"population_encoder.layers.{penultimate_block}",
        f"population_encoder.layers.{last_block}",
        "population_encoder.norm",
        "output_head",
    )
    for name, parameter in model.named_parameters():
        if name.startswith(prefixes):
            parameter.requires_grad_(True)
    selected = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not selected:
        raise AssertionError("A2M_eop fine-tune parameter selection is empty")
    return selected


def _amp_context(device: torch.device):
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def finetune_from_initial(
    *,
    payload: dict[str, object],
    archive_x: np.ndarray,
    archive_y: np.ndarray,
    augmentation_x: np.ndarray,
    augmentation_z: np.ndarray,
    device: torch.device,
    seed: int,
    steps: int = 50,
) -> tuple[nn.Module, dict[str, float | int]]:

    architecture, model = predictor_from_payload(payload)
    if architecture != ARCHITECTURE:
        raise AssertionError("A2M_eop checkpoint architecture changed")
    model.to(device=device, dtype=torch.float32).train()
    parameters = select_finetune_parameters(model)
    trainable = sum(parameter.numel() for parameter in parameters)
    total = sum(parameter.numel() for parameter in model.parameters())
    optimizer = AdamW(parameters, lr=1.0e-4, weight_decay=1.0e-4)
    generator = np.random.default_rng(seed)
    target_z = standardized_target(archive_y).astype(np.float32)
    pseudo_x = np.asarray(augmentation_x, dtype=np.float32)
    pseudo_z = np.asarray(augmentation_z, dtype=np.float32)
    started = time.monotonic()
    final_loss = math.nan
    for _ in range(steps):
        size = min(100, archive_x.shape[0])
        indices = generator.choice(archive_x.shape[0], size=size, replace=False)
        current_x = torch.from_numpy(np.asarray(archive_x[indices], dtype=np.float32)).to(
            device=device
        )[None]
        target = torch.from_numpy(target_z[indices]).to(device=device)[None].clamp(-8.0, 8.0)
        pseudo_size = min(100, pseudo_x.shape[0])
        pseudo_indices = generator.choice(pseudo_x.shape[0], size=pseudo_size, replace=False)
        current_pseudo_x = torch.from_numpy(pseudo_x[pseudo_indices]).to(device=device)[None]
        pseudo_target = (
            torch.from_numpy(pseudo_z[pseudo_indices]).to(device=device)[None].clamp(-8.0, 8.0)
        )
        optimizer.zero_grad(set_to_none=True)
        with _amp_context(device):
            prediction = model(current_x)
            regression = torch.nn.functional.smooth_l1_loss(
                prediction.float(), target.float(), beta=0.5
            )
            loss = (
                regression
                + 0.1 * pairwise_ranking_loss(prediction.float(), target.float())
                + 0.5 * elite_ranking_loss(prediction.float(), target.float())
            )
            pseudo_prediction = model(current_pseudo_x)
            augmentation_loss = torch.nn.functional.smooth_l1_loss(
                pseudo_prediction.float(), pseudo_target.float(), beta=0.5
            )
            loss = loss + 0.1 * augmentation_loss
        if not torch.isfinite(loss):
            raise FloatingPointError("A2M_eop fine-tune loss became NaN/Inf")
        loss.backward()
        gradient_norm = nn.utils.clip_grad_norm_(parameters, 1.0)
        if not torch.isfinite(gradient_norm):
            raise FloatingPointError("A2M_eop fine-tune gradient became NaN/Inf")
        optimizer.step()
        final_loss = float(loss.detach().item())
    model.eval().requires_grad_(False)
    return model, {
        "trainable_parameters": trainable,
        "total_parameters": total,
        "final_loss": final_loss,
        "seconds": time.monotonic() - started,
    }


@torch.inference_mode()
def predict(model: nn.Module, x: np.ndarray, device: torch.device) -> np.ndarray:
    current_x = torch.from_numpy(np.asarray(x, dtype=np.float32)).to(device=device)[None]
    with _amp_context(device):
        output = model(current_x)
    return output[0].float().cpu().numpy()
