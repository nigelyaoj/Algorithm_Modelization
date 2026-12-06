from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from a2m.history.config import ModelConfig


@dataclass(frozen=True)
class HistoryMutationConfig:
    history_length: int = 5
    population_size: int = 100
    d_model: int = 256
    n_heads: int = 8
    encoder_blocks: int = 4
    decoder_blocks: int = 3
    ff_multiplier: int = 4
    dropout: float = 0.0
    rope_base: float = 10_000.0
    layer_scale_init: float = 0.1
    fitness_clip: float = 8.0
    operator_attention_heads: int = 8
    operator_attention_head_dim: int = 32
    operator_qk_activation: Literal["layer_norm", "tanh"] = "layer_norm"
    mutation_mask_keep_probability: float = 0.5
    residual_operator: bool = False
    history_alignment: Literal["per_generation_rank", "current_individual"] = "per_generation_rank"
    fitness_feature_style: Literal["normalized_rank_zscore", "pom_standardized"] = (
        "normalized_rank_zscore"
    )
    use_population_position_embedding: bool = False
    use_population_geometry_features: bool = False
    use_population_coordinate_features: bool = False
    use_population_coordinate_set_features: bool = False
    coordinate_feature_dim: int = 500
    coordinate_feature_gate_init: float = 0.01
    coordinate_set_hidden_dim: int = 32
    coordinate_set_feature_clip: float = 8.0
    coordinate_set_use_fusion_gate: bool = False
    coordinate_set_gate_init: float = 0.5
    fixed_crossover_probability: float = 0.0
    learned_crossover: bool = False
    crossover_hidden_dim: int = 4
    gumbel_temperature: float = 1.0
    rotary_batch_chunk_size: int = 32_000

    def validate(self) -> None:
        if self.history_length < 1:
            raise ValueError("history_length must be positive")
        if self.population_size < 2:
            raise ValueError("population_size must be at least two")
        if self.operator_attention_heads < 1 or self.operator_attention_head_dim < 1:
            raise ValueError("operator attention dimensions must be positive")
        if self.operator_qk_activation not in {"layer_norm", "tanh"}:
            raise ValueError(f"unknown operator Q/K activation: {self.operator_qk_activation}")
        if not 0.0 < self.mutation_mask_keep_probability <= 1.0:
            raise ValueError("mutation mask keep probability must be in (0,1]")
        if not isinstance(self.residual_operator, bool):
            raise TypeError("residual operator flag must be boolean")
        if self.history_alignment not in {
            "per_generation_rank",
            "current_individual",
        }:
            raise ValueError(f"unknown history alignment: {self.history_alignment}")
        if self.fitness_feature_style not in {
            "normalized_rank_zscore",
            "pom_standardized",
        }:
            raise ValueError(f"unknown fitness feature style: {self.fitness_feature_style}")
        if not 0.0 <= self.fixed_crossover_probability <= 1.0:
            raise ValueError("fixed crossover probability must be in [0,1]")
        if self.learned_crossover and self.fixed_crossover_probability > 0.0:
            raise ValueError("learned and fixed crossover are mutually exclusive")
        if self.crossover_hidden_dim < 1:
            raise ValueError("crossover hidden dimension must be positive")
        if self.coordinate_feature_dim < 1:
            raise ValueError("coordinate feature dimension must be positive")
        if not math.isfinite(self.coordinate_feature_gate_init):
            raise ValueError("coordinate feature gate init must be finite")
        if self.coordinate_set_hidden_dim < 1:
            raise ValueError("coordinate set hidden dimension must be positive")
        if self.coordinate_set_feature_clip <= 0.0 or not math.isfinite(
            self.coordinate_set_feature_clip
        ):
            raise ValueError("coordinate set feature clip must be finite and positive")
        if not isinstance(self.coordinate_set_use_fusion_gate, bool):
            raise TypeError("coordinate-set fusion gate flag must be boolean")
        if not 0.0 < self.coordinate_set_gate_init < 1.0:
            raise ValueError("coordinate-set gate init must be in (0,1)")
        if self.coordinate_set_use_fusion_gate and not self.use_population_coordinate_set_features:
            raise ValueError("coordinate-set fusion gate requires coordinate-set features")
        if self.use_population_coordinate_set_features and (
            self.use_population_coordinate_features or self.use_population_geometry_features
        ):
            raise ValueError(
                "coordinate-set features are a complete X frontend and cannot "
                "be combined with fixed-coordinate or geometry frontends"
            )
        if self.gumbel_temperature <= 0.0 or not math.isfinite(self.gumbel_temperature):
            raise ValueError("gumbel temperature must be finite and positive")
        self.backbone_config().validate()

    def backbone_config(self) -> ModelConfig:
        return ModelConfig(
            d_model=self.d_model,
            n_heads=self.n_heads,
            n_blocks=self.encoder_blocks,
            decoder_blocks=self.decoder_blocks,
            ff_multiplier=self.ff_multiplier,
            dropout=self.dropout,
            rope_base=self.rope_base,
            layer_scale_init=self.layer_scale_init,
            fitness_clip=self.fitness_clip,
            rotary_batch_chunk_size=self.rotary_batch_chunk_size,
            sort_population_by_fitness=False,
            use_population_position_embedding=False,
        )
