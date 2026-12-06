from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelConfig:
    d_model: int = 384
    n_heads: int = 8
    n_blocks: int = 4
    decoder_blocks: int = 1
    ff_multiplier: int = 4
    dropout: float = 0.05
    rope_base: float = 10000.0
    layer_scale_init: float = 0.1
    fitness_clip: float = 8.0
    delta_log_var_min: float = -12.0
    delta_log_var_max: float = 2.0
    delta_log_var_init: float = -4.0
    zero_init_delta_mean_head: bool = True
    rotary_batch_chunk_size: int = 32000
    sort_population_by_fitness: bool = False
    use_population_position_embedding: bool = False

    def validate(self) -> None:
        if self.d_model < 1:
            raise ValueError("d_model must be >= 1")
        if self.n_heads < 1 or self.d_model % self.n_heads != 0:
            raise ValueError("n_heads must divide d_model")
        if (self.d_model // self.n_heads) % 2 != 0:
            raise ValueError("attention head dimension must be even for RoPE")
        if self.n_blocks < 1:
            raise ValueError("n_blocks must be >= 1")
        if self.decoder_blocks < 1:
            raise ValueError("decoder_blocks must be >= 1")
        if self.ff_multiplier < 1:
            raise ValueError("ff_multiplier must be >= 1")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if self.rope_base <= 1.0:
            raise ValueError("rope_base must be > 1")
        if self.layer_scale_init <= 0.0:
            raise ValueError("layer_scale_init must be > 0")
        if self.fitness_clip <= 0.0:
            raise ValueError("fitness_clip must be > 0")
        if not self.delta_log_var_min < self.delta_log_var_max:
            raise ValueError("delta_log_var_min must be less than delta_log_var_max")
        if not self.delta_log_var_min < self.delta_log_var_init < self.delta_log_var_max:
            raise ValueError("delta_log_var_init must lie strictly between the configured bounds")
        if self.rotary_batch_chunk_size < 1:
            raise ValueError("rotary_batch_chunk_size must be >= 1")
