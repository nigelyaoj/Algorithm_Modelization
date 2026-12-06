from __future__ import annotations

import math
from dataclasses import asdict
from typing import TypedDict

import torch
from torch import Tensor, nn

from a2m.history.fitness import population_fitness_features
from a2m.history.model import AxialHistoryBlock, FutureQueryDecoderBlock

from .config import HistoryMutationConfig as HistoryMutationConfig
from .crossover import _POMLearnedCrossover
from .features import (
    _masked_population_coordinate_features,
    _pom_fitness_rank_features,
    _population_coordinate_set_tokens,
    _population_geometry_features,
    _rank_order_history,
    align_history_to_current_fitness,
)


class HistoryMutationProposal(TypedDict):
    parent_x: Tensor
    parent_y: Tensor
    candidate_x: Tensor
    mutation_x: Tensor
    mutation_matrix: Tensor
    crossover_mask: Tensor
    crossover_rate: Tensor


class HistoryTransformerMutation(nn.Module):
    def __init__(self, config: HistoryMutationConfig = HistoryMutationConfig()) -> None:
        super().__init__()
        config.validate()
        self.config = config
        backbone = config.backbone_config()
        self.fitness_embed = nn.Sequential(
            nn.Linear(2, config.d_model),
            nn.GELU(),
            nn.LayerNorm(config.d_model),
        )
        self.population_geometry_embed = (
            nn.Sequential(
                nn.Linear(2 * config.population_size, config.d_model),
                nn.GELU(),
                nn.LayerNorm(config.d_model),
            )
            if config.use_population_geometry_features
            else None
        )
        self.population_coordinate_embed = (
            nn.Sequential(
                nn.Linear(2 * config.coordinate_feature_dim, config.d_model),
                nn.Tanh(),
            )
            if config.use_population_coordinate_features
            else None
        )
        self.coordinate_feature_gate = (
            nn.Parameter(torch.tensor(config.coordinate_feature_gate_init))
            if config.use_population_coordinate_features
            else None
        )
        self.population_coordinate_set_encoder = (
            nn.Sequential(
                nn.Linear(3, config.coordinate_set_hidden_dim),
                nn.GELU(),
                nn.Linear(
                    config.coordinate_set_hidden_dim,
                    config.coordinate_set_hidden_dim,
                ),
                nn.GELU(),
            )
            if config.use_population_coordinate_set_features
            else None
        )
        self.population_coordinate_set_embed = (
            nn.Sequential(
                nn.Linear(2 * config.coordinate_set_hidden_dim, config.d_model),
                nn.GELU(),
                nn.LayerNorm(config.d_model),
            )
            if config.use_population_coordinate_set_features
            else None
        )
        self.population_position_embedding = (
            nn.Embedding(config.population_size, config.d_model)
            if config.use_population_position_embedding
            else None
        )
        if self.population_position_embedding is not None:
            nn.init.normal_(
                self.population_position_embedding.weight,
                mean=0.0,
                std=0.02,
            )
        coordinate_set_fusion_inputs = 2 + int(self.population_position_embedding is not None)
        self.coordinate_set_input_fusion = (
            nn.Sequential(
                nn.Linear(
                    coordinate_set_fusion_inputs * config.d_model,
                    config.d_model,
                ),
                nn.GELU(),
                nn.LayerNorm(config.d_model),
            )
            if config.use_population_coordinate_set_features
            else None
        )
        self.coordinate_set_fusion_gate = (
            nn.Linear(
                coordinate_set_fusion_inputs * config.d_model,
                config.d_model,
            )
            if (
                config.use_population_coordinate_set_features
                and config.coordinate_set_use_fusion_gate
            )
            else None
        )
        if self.coordinate_set_fusion_gate is not None:
            nn.init.zeros_(self.coordinate_set_fusion_gate.weight)
            initial_logit = math.log(
                config.coordinate_set_gate_init / (1.0 - config.coordinate_set_gate_init)
            )
            nn.init.constant_(self.coordinate_set_fusion_gate.bias, initial_logit)
        self.encoder_blocks = nn.ModuleList(
            AxialHistoryBlock(backbone) for _ in range(config.encoder_blocks)
        )
        self.encoder_norm = nn.LayerNorm(config.d_model)
        self.decoder_blocks = nn.ModuleList(
            FutureQueryDecoderBlock(backbone) for _ in range(config.decoder_blocks)
        )
        self.decoder_norm = nn.LayerNorm(config.d_model)

        operator_width = config.operator_attention_heads * config.operator_attention_head_dim
        self.query_projection = nn.Linear(config.d_model, operator_width)
        self.key_projection = nn.Linear(config.d_model, operator_width)
        if config.operator_qk_activation == "tanh":
            self.query_norm: nn.Module = nn.Tanh()
            self.key_norm: nn.Module = nn.Tanh()
        else:
            self.query_norm = nn.LayerNorm(operator_width)
            self.key_norm = nn.LayerNorm(operator_width)
        self.head_mix = nn.Parameter(
            torch.full(
                (config.operator_attention_heads,),
                1.0 / config.operator_attention_heads,
            )
        )
        self.learned_crossover = _POMLearnedCrossover(config) if config.learned_crossover else None

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def config_dict(self) -> dict[str, object]:
        return asdict(self.config)

    def forward(
        self,
        *,
        history_x: Tensor,
        history_y: Tensor,
        true_dim: Tensor | None = None,
    ) -> HistoryMutationProposal:
        self._validate(history_x=history_x, history_y=history_y)
        if self.config.history_alignment == "current_individual":
            sorted_x, sorted_y = align_history_to_current_fitness(history_x, history_y)
        else:
            sorted_x, sorted_y = _rank_order_history(history_x, history_y)
        state = self._encode_state(sorted_x, sorted_y, true_dim)
        mutation_matrix = self._predict_operator(state)
        return self._make_proposal(sorted_x, sorted_y, mutation_matrix)

    def _encode_state(self, sorted_x: Tensor, sorted_y: Tensor, true_dim: Tensor | None) -> Tensor:
        if self.config.fitness_feature_style == "pom_standardized":
            features = _pom_fitness_rank_features(sorted_y)
        else:
            features = population_fitness_features(
                sorted_y,
                clip=self.config.fitness_clip,
            )
        features = features.to(dtype=sorted_x.dtype)
        fitness_hidden = self.fitness_embed(features)
        position_context: Tensor | None = None
        if self.population_position_embedding is not None:
            population_positions = torch.arange(
                self.config.population_size, device=fitness_hidden.device
            )
            position_context = self.population_position_embedding(population_positions)
        if self.population_coordinate_set_encoder is not None:
            if (
                self.population_coordinate_set_embed is None
                or self.coordinate_set_input_fusion is None
            ):
                raise AssertionError("coordinate-set frontend is incomplete")
            coordinate_tokens, coordinate_mask = _population_coordinate_set_tokens(
                sorted_x,
                true_dim=true_dim,
                feature_clip=self.config.coordinate_set_feature_clip,
            )
            encoded_coordinates = self.population_coordinate_set_encoder(coordinate_tokens)
            valid = coordinate_mask.to(dtype=encoded_coordinates.dtype)
            valid_count = valid.sum(dim=-2).clamp_min(1.0)
            coordinate_mean = (encoded_coordinates * valid).sum(dim=-2) / valid_count
            coordinate_rms = (
                (
                    (encoded_coordinates.float().square() * valid.float()).sum(dim=-2)
                    / valid_count.float()
                )
                .sqrt()
                .to(dtype=encoded_coordinates.dtype)
            )
            coordinate_summary = torch.cat((coordinate_mean, coordinate_rms), dim=-1)
            coordinate_hidden = self.population_coordinate_set_embed(coordinate_summary)
            fusion_inputs = [fitness_hidden, coordinate_hidden]
            if position_context is not None:
                fusion_inputs.append(position_context[None, None, :, :].expand_as(fitness_hidden))
            fusion_context = torch.cat(fusion_inputs, dim=-1)
            if self.coordinate_set_fusion_gate is not None:
                feature_gate = torch.sigmoid(self.coordinate_set_fusion_gate(fusion_context))
                fusion_inputs[1] = feature_gate * coordinate_hidden
                fusion_context = torch.cat(fusion_inputs, dim=-1)
            hidden = self.coordinate_set_input_fusion(fusion_context)
        else:
            hidden = fitness_hidden
            if self.population_geometry_embed is not None:
                geometry = _population_geometry_features(sorted_x)
                hidden = hidden + self.population_geometry_embed(geometry)
            if self.population_coordinate_embed is not None:
                coordinate_features = _masked_population_coordinate_features(
                    sorted_x,
                    true_dim=true_dim,
                    feature_dim=self.config.coordinate_feature_dim,
                )
                coordinate_hidden = self.population_coordinate_embed(coordinate_features)
                if self.coordinate_feature_gate is None:
                    raise AssertionError("coordinate feature gate unexpectedly missing")
                hidden = hidden + self.coordinate_feature_gate * coordinate_hidden
            if position_context is not None:
                hidden = hidden + position_context[None, None, :, :]
        return hidden

    def _predict_operator(self, hidden: Tensor) -> Tensor:
        positions = torch.arange(
            -(self.config.history_length - 1),
            1,
            dtype=torch.float32,
            device=hidden.device,
        )
        for block in self.encoder_blocks:
            hidden = block(hidden, temporal_positions=positions)
        hidden = self.encoder_norm(hidden)
        source_hidden = hidden[:, -1]

        query_hidden = source_hidden
        future_position = torch.ones((1,), dtype=torch.float32, device=hidden.device)
        for block in self.decoder_blocks:
            query_hidden = block(
                query_hidden,
                history=hidden,
                history_positions=positions,
                future_position=future_position,
            )
        query_hidden = self.decoder_norm(query_hidden)
        mutation_matrix = self._operator_matrix(
            target_hidden=query_hidden,
            source_hidden=source_hidden,
        )
        return mutation_matrix

    def _make_proposal(
        self, sorted_x: Tensor, sorted_y: Tensor, mutation_matrix: Tensor
    ) -> HistoryMutationProposal:
        parent_x = sorted_x[:, -1]
        parent_y = sorted_y[:, -1]
        operator_x = torch.matmul(mutation_matrix, parent_x)
        mutation_x = parent_x + operator_x if self.config.residual_operator else operator_x
        if self.learned_crossover is not None:
            candidate_x, crossover_rate, crossover_mask = self.learned_crossover(
                parent_x=parent_x,
                parent_y=parent_y,
                mutation_x=mutation_x,
            )
        elif self.config.fixed_crossover_probability > 0.0:
            crossover_mask = torch.rand_like(mutation_x) < self.config.fixed_crossover_probability
            candidate_x = torch.where(crossover_mask, mutation_x, parent_x)
            crossover_rate = torch.full_like(parent_y, self.config.fixed_crossover_probability)
        else:
            crossover_mask = torch.ones_like(mutation_x, dtype=torch.bool)
            candidate_x = mutation_x
            crossover_rate = torch.ones_like(parent_y)
        return {
            "parent_x": parent_x,
            "parent_y": parent_y,
            "candidate_x": candidate_x,
            "mutation_x": mutation_x,
            "mutation_matrix": mutation_matrix,
            "crossover_mask": crossover_mask,
            "crossover_rate": crossover_rate,
        }

    def _operator_matrix(self, *, target_hidden: Tensor, source_hidden: Tensor) -> Tensor:
        batch_size = target_hidden.shape[0]
        head_shape = (
            batch_size,
            self.config.population_size,
            self.config.operator_attention_heads,
            self.config.operator_attention_head_dim,
        )
        query = self.query_norm(self.query_projection(target_hidden)).reshape(head_shape)
        key = self.key_norm(self.key_projection(source_hidden)).reshape(head_shape)
        scores = torch.einsum("bihd,bjhd->bhij", query, key) / math.sqrt(
            float(self.config.operator_attention_head_dim)
        )
        matrix = torch.tanh(torch.einsum("h,bhij->bij", self.head_mix, scores))
        keep = torch.rand_like(matrix) < self.config.mutation_mask_keep_probability
        diagonal = torch.eye(
            self.config.population_size,
            dtype=torch.bool,
            device=matrix.device,
        )[None]
        return matrix * (keep | diagonal).to(dtype=matrix.dtype)

    def _validate(self, *, history_x: Tensor, history_y: Tensor) -> None:
        if history_x.ndim != 4 or history_y.ndim != 3:
            raise ValueError("history_x/history_y must be [B,K,N,D] and [B,K,N]")
        if history_x.shape[:3] != history_y.shape:
            raise ValueError("history population axes must match")
        if history_x.shape[1:3] != (
            self.config.history_length,
            self.config.population_size,
        ):
            raise ValueError("history length or population size differs from config")
        if not history_x.is_floating_point() or not history_y.is_floating_point():
            raise TypeError("history tensors must be floating point")
        if not torch.isfinite(history_x).all() or not torch.isfinite(history_y).all():
            raise FloatingPointError("history tensors contain non-finite values")


__all__ = [
    "HistoryMutationConfig",
    "HistoryMutationProposal",
    "HistoryTransformerMutation",
    "align_history_to_current_fitness",
]
