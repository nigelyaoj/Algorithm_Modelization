from __future__ import annotations

from functools import wraps
from typing import Callable

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint


def enable_activation_checkpointing() -> None:
    from a2m.history.model import AxialHistoryBlock, FutureQueryDecoderBlock
    from a2m.policy.history_mutation import HistoryTransformerMutation

    def wrap(original: Callable[..., Tensor]) -> Callable[..., Tensor]:
        @wraps(original)
        def forward(module: nn.Module, *args: object, **kwargs: object) -> Tensor:
            if not module.training or not torch.is_grad_enabled():
                return original(module, *args, **kwargs)
            return checkpoint(
                original, module, *args, use_reentrant=False, preserve_rng_state=True, **kwargs
            )

        return forward

    for block in (AxialHistoryBlock, FutureQueryDecoderBlock):
        if not getattr(block, "_checkpointed", False):
            block.forward = wrap(block.forward)
            block._checkpointed = True

    if not getattr(HistoryTransformerMutation, "_cpu_saved_tensors", False):
        original_forward = HistoryTransformerMutation.forward

        @wraps(original_forward)
        def forward_with_cpu_saved_tensors(
            module: nn.Module, *args: object, **kwargs: object
        ) -> dict[str, Tensor]:
            if not module.training or not torch.is_grad_enabled():
                return original_forward(module, *args, **kwargs)

            with torch.autograd.graph.save_on_cpu(pin_memory=True):
                return original_forward(module, *args, **kwargs)

        HistoryTransformerMutation.forward = forward_with_cpu_saved_tensors
        HistoryTransformerMutation._cpu_saved_tensors = True
