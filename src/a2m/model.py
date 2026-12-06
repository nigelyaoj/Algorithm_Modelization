from __future__ import annotations

from pathlib import Path

import torch

from a2m.policy.config import HistoryMutationConfig as A2MConfig
from a2m.policy.history_mutation import HistoryTransformerMutation as A2M


def load_policy(checkpoint: str | Path, device: str = "cpu") -> A2M:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    config = A2MConfig(**payload["model_config"])
    previous_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float32)
        model = A2M(config)
    finally:
        torch.set_default_dtype(previous_dtype)
    model.load_state_dict(payload["model"], strict=True)
    return model.to(device).eval()


__all__ = ["A2M", "A2MConfig", "load_policy"]
