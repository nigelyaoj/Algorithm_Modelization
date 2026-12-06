from __future__ import annotations

from dataclasses import asdict

import torch

from a2m.policy.history_mutation import (
    HistoryMutationConfig,
    HistoryTransformerMutation,
)

from .runtime import OPERATOR_HEAD_STATE_KEYS


def validate_shared_initialization_config(
    *,
    source: dict[str, object],
    target: dict[str, object],
) -> None:

    expected_source = dict(target)
    expected_source["learned_crossover"] = False
    expected_source["residual_operator"] = source.get("residual_operator", False)
    expected_source["fixed_crossover_probability"] = source.get("fixed_crossover_probability", 0.0)
    if source != expected_source:
        differing = sorted(
            key
            for key in set(source) | set(expected_source)
            if source.get(key) != expected_source.get(key)
        )
        raise ValueError(
            "shared initialization model config differs outside learned crossover "
            "and parameter-free proposal semantics: "
            f"{differing}"
        )


def normalized_model_config(raw: dict[str, object]) -> dict[str, object]:

    return asdict(HistoryMutationConfig(**raw))


def validate_residual_initialization_config(
    *,
    source: dict[str, object],
    target: dict[str, object],
) -> None:

    expected_source = dict(target)

    expected_source["residual_operator"] = source.get("residual_operator", False)
    expected_source["fixed_crossover_probability"] = source.get("fixed_crossover_probability", 0.0)
    if source != expected_source:
        differing = sorted(
            key
            for key in set(source) | set(expected_source)
            if source.get(key) != expected_source.get(key)
        )
        raise ValueError(
            "parameter-free initialization model config differs outside "
            "residual_operator and fixed_crossover_probability: "
            f"{differing}"
        )


def load_shared_weights_with_fresh_crossover(
    model: HistoryTransformerMutation,
    source_state: dict[str, torch.Tensor],
) -> tuple[str, ...]:
    incompatible = model.load_state_dict(source_state, strict=False)
    missing = tuple(sorted(incompatible.missing_keys))
    unexpected = tuple(sorted(incompatible.unexpected_keys))
    if unexpected:
        raise ValueError(f"unexpected supervised state keys: {unexpected}")
    if not missing or any(not key.startswith("learned_crossover.") for key in missing):
        raise ValueError(
            "fresh-crossover initialization must miss only learned_crossover keys; "
            f"missing={missing}"
        )
    return missing


def capture_operator_head_state(
    model: HistoryTransformerMutation,
) -> dict[str, torch.Tensor]:
    state = model.state_dict()
    missing = [name for name in OPERATOR_HEAD_STATE_KEYS if name not in state]
    if missing:
        raise KeyError(f"operator head state is missing keys: {missing}")
    return {name: state[name].detach().clone() for name in OPERATOR_HEAD_STATE_KEYS}


def restore_operator_head_state(
    model: HistoryTransformerMutation,
    state: dict[str, torch.Tensor],
) -> int:
    if set(state) != set(OPERATOR_HEAD_STATE_KEYS):
        raise ValueError("operator head reset state has unexpected keys")
    target = model.state_dict()
    parameter_count = 0
    with torch.no_grad():
        for name in OPERATOR_HEAD_STATE_KEYS:
            if state[name].shape != target[name].shape:
                raise ValueError(
                    f"operator head reset shape mismatch for {name}: "
                    f"{tuple(state[name].shape)} != {tuple(target[name].shape)}"
                )
            target[name].copy_(state[name])
            parameter_count += state[name].numel()
    return parameter_count
