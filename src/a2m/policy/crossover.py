from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .config import HistoryMutationConfig
from .features import _standardize


class _POMLearnedCrossover(nn.Module):
    def __init__(self, config: HistoryMutationConfig) -> None:
        super().__init__()
        self.config = config
        self.network = nn.Sequential(
            nn.Linear(3, config.crossover_hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(config.crossover_hidden_dim),
            nn.Linear(config.crossover_hidden_dim, 1),
            nn.Sigmoid(),
        )
        ranks = torch.arange(config.population_size, dtype=torch.float32)
        self.register_buffer(
            "standardized_ranks",
            _standardize(ranks, dim=0).view(1, -1, 1),
        )

    def forward(
        self,
        *,
        parent_x: Tensor,
        parent_y: Tensor,
        mutation_x: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        normalized_fitness = _standardize(parent_y, dim=-1).to(parent_x.dtype)
        ranks = self.standardized_ranks.to(parent_x.dtype).expand(parent_x.shape[0], -1, -1)
        combined = torch.cat((parent_x, mutation_x), dim=-1)
        normalized = _standardize(combined, dim=-1)
        dimension = parent_x.shape[-1]
        parent_normalized = normalized[..., :dimension]
        mutation_normalized = normalized[..., dimension:]
        denominator = (
            parent_normalized.square().sum(dim=-1).sqrt()
            * mutation_normalized.square().sum(dim=-1).sqrt()
        ).clamp_min(1.0e-8)
        similarity = (parent_normalized * mutation_normalized).sum(dim=-1) / denominator
        similarity = _standardize(similarity, dim=-1).to(parent_x.dtype)
        tokens = torch.cat(
            (normalized_fitness[..., None], ranks, similarity[..., None]),
            dim=-1,
        )
        crossover_rate = self.network(tokens)[..., 0]
        rate_logits = crossover_rate[..., None].expand_as(parent_x)
        random_threshold = torch.rand_like(parent_x)

        logits = torch.stack((rate_logits, random_threshold), dim=-1)
        hard_mask = F.gumbel_softmax(
            logits,
            tau=self.config.gumbel_temperature,
            hard=True,
            dim=-1,
        )
        mutation_mask = hard_mask[..., 1]
        candidate_x = hard_mask[..., 0] * parent_x + mutation_mask * mutation_x
        return candidate_x, crossover_rate, mutation_mask > 0.5
