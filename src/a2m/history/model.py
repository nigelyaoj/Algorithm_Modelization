from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as torch_f

from .config import ModelConfig


class RotaryAttention(nn.Module):
    def __init__(
        self,
        *,
        width: int,
        n_heads: int,
        dropout: float,
        rope_base: float,
        batch_row_chunk_size: int = 32000,
    ) -> None:
        super().__init__()
        if width % n_heads != 0:
            raise ValueError("n_heads must divide attention width")
        self.width = int(width)
        self.n_heads = int(n_heads)
        self.head_dim = self.width // self.n_heads
        if self.head_dim % 2 != 0:
            raise ValueError("RoPE requires an even attention head dimension")
        self.dropout = float(dropout)
        self.batch_row_chunk_size = int(batch_row_chunk_size)
        if self.batch_row_chunk_size < 1:
            raise ValueError("batch_row_chunk_size must be >= 1")
        self.q_proj = nn.Linear(width, width)
        self.k_proj = nn.Linear(width, width)
        self.v_proj = nn.Linear(width, width)
        self.out_proj = nn.Linear(width, width)
        frequencies = 1.0 / (
            float(rope_base)
            ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim)
        )
        self.register_buffer("inverse_frequencies", frequencies, persistent=False)

    def forward(
        self,
        *,
        query: torch.Tensor,
        key_value: torch.Tensor,
        query_positions: torch.Tensor,
        key_positions: torch.Tensor,
    ) -> torch.Tensor:
        if query.ndim != 3 or key_value.ndim != 3:
            raise ValueError("RotaryAttention expects [batch, sequence, width] tensors")
        if query.shape[0] != key_value.shape[0]:
            raise ValueError("query and key_value batch sizes must match")
        if query.shape[-1] != self.width or key_value.shape[-1] != self.width:
            raise ValueError(f"attention width must be {self.width}")
        if query_positions.numel() != query.shape[1]:
            raise ValueError("query_positions length must match query sequence length")
        if key_positions.numel() != key_value.shape[1]:
            raise ValueError("key_positions length must match key sequence length")

        if query.shape[0] <= self.batch_row_chunk_size:
            return self._forward_chunk(
                query=query,
                key_value=key_value,
                query_positions=query_positions,
                key_positions=key_positions,
            )
        chunks = [
            self._forward_chunk(
                query=query[start : start + self.batch_row_chunk_size],
                key_value=key_value[start : start + self.batch_row_chunk_size],
                query_positions=query_positions,
                key_positions=key_positions,
            )
            for start in range(0, query.shape[0], self.batch_row_chunk_size)
        ]
        return torch.cat(chunks, dim=0)

    def _forward_chunk(
        self,
        *,
        query: torch.Tensor,
        key_value: torch.Tensor,
        query_positions: torch.Tensor,
        key_positions: torch.Tensor,
    ) -> torch.Tensor:
        q = self._split_heads(self.q_proj(query))
        k = self._split_heads(self.k_proj(key_value))
        v = self._split_heads(self.v_proj(key_value))
        q = self._apply_rope(q, query_positions)
        k = self._apply_rope(k, key_positions)
        attended = torch_f.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=False,
        )
        merged = (
            attended.transpose(1, 2)
            .contiguous()
            .reshape(query.shape[0], query.shape[1], self.width)
        )
        return self.out_proj(merged)

    def _split_heads(self, values: torch.Tensor) -> torch.Tensor:
        return values.reshape(
            values.shape[0], values.shape[1], self.n_heads, self.head_dim
        ).transpose(1, 2)

    def _apply_rope(
        self,
        values: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        position_values = positions.to(
            device=values.device, dtype=self.inverse_frequencies.dtype
        ).reshape(-1)
        angles = torch.outer(position_values, self.inverse_frequencies)
        cosine = angles.cos().to(dtype=values.dtype)[None, None, :, :]
        sine = angles.sin().to(dtype=values.dtype)[None, None, :, :]
        even = values[..., 0::2]
        odd = values[..., 1::2]
        rotated_even = even * cosine - odd * sine
        rotated_odd = even * sine + odd * cosine
        return torch.stack([rotated_even, rotated_odd], dim=-1).flatten(-2)


class FeedForward(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        hidden_width = config.d_model * config.ff_multiplier
        self.layers = nn.Sequential(
            nn.Linear(config.d_model, hidden_width),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(hidden_width, config.d_model),
        )

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.layers(hidden)


class AxialHistoryBlock(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        width = config.d_model
        self.population_norm = nn.LayerNorm(width)
        self.population_attention = nn.MultiheadAttention(
            embed_dim=width,
            num_heads=config.n_heads,
            dropout=config.dropout,
            batch_first=True,
        )
        self.temporal_norm = nn.LayerNorm(width)
        self.temporal_attention = RotaryAttention(
            width=width,
            n_heads=config.n_heads,
            dropout=config.dropout,
            rope_base=config.rope_base,
            batch_row_chunk_size=config.rotary_batch_chunk_size,
        )
        self.ffn_norm = nn.LayerNorm(width)
        self.ffn = FeedForward(config)
        self.residual_dropout = nn.Dropout(config.dropout)
        initial_scale = float(config.layer_scale_init)
        self.population_scale = nn.Parameter(torch.full((width,), initial_scale))
        self.temporal_scale = nn.Parameter(torch.full((width,), initial_scale))
        self.ffn_scale = nn.Parameter(torch.full((width,), initial_scale))

    def forward(
        self,
        hidden: torch.Tensor,
        *,
        temporal_positions: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, history_length, population_size, width = hidden.shape

        population_rows = self.population_norm(hidden).reshape(
            batch_size * history_length, population_size, width
        )
        population_out, _ = self.population_attention(
            population_rows,
            population_rows,
            population_rows,
            need_weights=False,
        )
        population_out = population_out.reshape(batch_size, history_length, population_size, width)
        hidden = hidden + self.residual_dropout(population_out * self.population_scale)

        temporal_rows = (
            self.temporal_norm(hidden)
            .permute(0, 2, 1, 3)
            .reshape(batch_size * population_size, history_length, width)
        )
        temporal_out = self.temporal_attention(
            query=temporal_rows,
            key_value=temporal_rows,
            query_positions=temporal_positions,
            key_positions=temporal_positions,
        )
        temporal_out = temporal_out.reshape(
            batch_size, population_size, history_length, width
        ).permute(0, 2, 1, 3)
        hidden = hidden + self.residual_dropout(temporal_out * self.temporal_scale)
        return hidden + self.residual_dropout(self.ffn(self.ffn_norm(hidden)) * self.ffn_scale)


class FutureQueryDecoderBlock(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        width = config.d_model
        self.query_norm = nn.LayerNorm(width)
        self.history_norm = nn.LayerNorm(width)
        self.temporal_cross_attention = RotaryAttention(
            width=width,
            n_heads=config.n_heads,
            dropout=config.dropout,
            rope_base=config.rope_base,
            batch_row_chunk_size=config.rotary_batch_chunk_size,
        )
        self.population_norm = nn.LayerNorm(width)
        self.population_attention = nn.MultiheadAttention(
            embed_dim=width,
            num_heads=config.n_heads,
            dropout=config.dropout,
            batch_first=True,
        )
        self.ffn_norm = nn.LayerNorm(width)
        self.ffn = FeedForward(config)
        self.residual_dropout = nn.Dropout(config.dropout)
        initial_scale = float(config.layer_scale_init)
        self.cross_scale = nn.Parameter(torch.full((width,), initial_scale))
        self.population_scale = nn.Parameter(torch.full((width,), initial_scale))
        self.ffn_scale = nn.Parameter(torch.full((width,), initial_scale))

    def forward(
        self,
        query: torch.Tensor,
        *,
        history: torch.Tensor,
        history_positions: torch.Tensor,
        future_position: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, history_length, population_size, width = history.shape
        if query.shape != (batch_size, population_size, width):
            raise ValueError(
                f"decoder query shape={query.shape}, expected "
                f"{(batch_size, population_size, width)}"
            )
        query_rows = self.query_norm(query).reshape(batch_size * population_size, 1, width)
        history_rows = (
            self.history_norm(history)
            .permute(0, 2, 1, 3)
            .reshape(batch_size * population_size, history_length, width)
        )
        cross_out = self.temporal_cross_attention(
            query=query_rows,
            key_value=history_rows,
            query_positions=future_position,
            key_positions=history_positions,
        ).reshape(batch_size, population_size, width)
        query = query + self.residual_dropout(cross_out * self.cross_scale)

        population_rows = self.population_norm(query)
        population_out, _ = self.population_attention(
            population_rows,
            population_rows,
            population_rows,
            need_weights=False,
        )
        query = query + self.residual_dropout(population_out * self.population_scale)
        return query + self.residual_dropout(self.ffn(self.ffn_norm(query)) * self.ffn_scale)
