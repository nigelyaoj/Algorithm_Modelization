from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Union

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class PredictorConfig:
    coordinate_hidden: int = 64
    d_model: int = 128
    n_heads: int = 4
    n_blocks: int = 2
    ff_multiplier: int = 4
    dropout: float = 0.0
    feature_clip: float = 8.0

    def validate(self) -> None:
        if min(self.coordinate_hidden, self.d_model, self.n_heads, self.n_blocks) < 1:
            raise ValueError("predictor widths and depths must be positive")
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if self.ff_multiplier < 1:
            raise ValueError("ff_multiplier must be positive")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0,1)")
        if self.feature_clip <= 0.0:
            raise ValueError("feature_clip must be positive")


@dataclass(frozen=True)
class PointwisePredictorConfig:
    coordinate_hidden: int = 32
    head_hidden: int = 32
    feature_clip: float = 8.0

    def validate(self) -> None:
        if min(self.coordinate_hidden, self.head_hidden) < 1:
            raise ValueError("pointwise predictor widths must be positive")
        if self.feature_clip <= 0.0:
            raise ValueError("feature_clip must be positive")


@dataclass(frozen=True)
class MaskedPredictorConfig:
    max_dimension: int = 500
    d_model: int = 96
    n_heads: int = 4
    n_blocks: int = 2
    ff_multiplier: int = 4
    adapter_rank: int = 8
    shared_coordinate_hidden: int = 0
    masked_gate_init: float = -2.0
    dropout: float = 0.0
    feature_clip: float = 8.0

    def validate(self) -> None:
        if (
            min(
                self.max_dimension,
                self.d_model,
                self.n_heads,
                self.n_blocks,
                self.adapter_rank,
            )
            < 1
        ):
            raise ValueError("masked predictor widths and depths must be positive")
        if self.shared_coordinate_hidden < 0:
            raise ValueError("shared_coordinate_hidden must be non-negative")
        if not math.isfinite(self.masked_gate_init):
            raise ValueError("masked_gate_init must be finite")
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if self.ff_multiplier < 1:
            raise ValueError("ff_multiplier must be positive")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0,1)")
        if self.feature_clip <= 0.0:
            raise ValueError("feature_clip must be positive")


class PointwiseX2YPredictor(nn.Module):
    def __init__(
        self,
        config: PointwisePredictorConfig = PointwisePredictorConfig(),
    ) -> None:
        super().__init__()
        config.validate()
        self.config = config
        self.coordinate_encoder = nn.Sequential(
            nn.Linear(4, config.coordinate_hidden),
            nn.GELU(),
            nn.Linear(config.coordinate_hidden, config.coordinate_hidden),
            nn.GELU(),
        )
        self.output_head = nn.Sequential(
            nn.Linear(3 * config.coordinate_hidden, config.head_hidden),
            nn.GELU(),
            nn.Linear(config.head_hidden, 1),
        )

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def config_dict(self) -> dict[str, object]:
        return asdict(self.config)

    def forward(self, current_x: Tensor) -> Tensor:
        if current_x.ndim != 3:
            raise ValueError("current_x must have shape [batch,population,dimension]")
        if min(current_x.shape) < 1:
            raise ValueError("current_x axes must be non-empty")
        if not torch.isfinite(current_x).all():
            raise ValueError("current_x contains a non-finite value")
        values = current_x.float()
        dimension = values.shape[-1]
        if dimension == 1:
            positions = torch.zeros((1,), device=values.device, dtype=values.dtype)
        else:
            positions = torch.linspace(
                -1.0,
                1.0,
                dimension,
                device=values.device,
                dtype=values.dtype,
            )
        position_feature = positions.view(1, 1, dimension).expand_as(values)
        coordinate_tokens = torch.stack(
            (values, values.square(), values.abs(), position_feature), dim=-1
        ).clamp(min=-self.config.feature_clip, max=self.config.feature_clip)
        encoded = self.coordinate_encoder(coordinate_tokens)
        coordinate_mean = encoded.mean(dim=2)
        coordinate_rms = encoded.square().mean(dim=2).sqrt()
        coordinate_max = encoded.max(dim=2).values
        summary = torch.cat((coordinate_mean, coordinate_rms, coordinate_max), dim=-1)
        return self.output_head(summary)[..., 0]


class CurrentPopulationX2YPredictor(nn.Module):
    def __init__(self, config: PredictorConfig = PredictorConfig()) -> None:
        super().__init__()
        config.validate()
        self.config = config
        self.coordinate_encoder = nn.Sequential(
            nn.Linear(5, config.coordinate_hidden),
            nn.GELU(),
            nn.Linear(config.coordinate_hidden, config.coordinate_hidden),
            nn.GELU(),
        )
        self.individual_embed = nn.Sequential(
            nn.Linear(2 * config.coordinate_hidden + 6, config.d_model),
            nn.GELU(),
            nn.LayerNorm(config.d_model),
        )
        layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.n_heads,
            dim_feedforward=config.ff_multiplier * config.d_model,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.population_encoder = nn.TransformerEncoder(
            layer,
            num_layers=config.n_blocks,
            norm=nn.LayerNorm(config.d_model),
            enable_nested_tensor=False,
        )
        self.output_head = nn.Sequential(
            nn.Linear(config.d_model, config.d_model // 2),
            nn.GELU(),
            nn.Linear(config.d_model // 2, 1),
        )

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def config_dict(self) -> dict[str, object]:
        return asdict(self.config)

    def forward(self, current_x: Tensor) -> Tensor:
        if current_x.ndim != 3:
            raise ValueError("current_x must have shape [batch,population,dimension]")
        if min(current_x.shape) < 1:
            raise ValueError("current_x axes must be non-empty")
        if not torch.isfinite(current_x).all():
            raise ValueError("current_x contains a non-finite value")

        values = current_x.float()
        global_rms = values.square().mean(dim=(-2, -1), keepdim=True).sqrt()
        normalized = values / global_rms.clamp_min(1.0e-6)
        population_mean = normalized.mean(dim=1, keepdim=True)
        centered = normalized - population_mean
        coordinate_tokens = torch.stack(
            (
                normalized,
                centered,
                normalized.abs(),
                centered.abs(),
                normalized.square(),
            ),
            dim=-1,
        ).clamp(min=-self.config.feature_clip, max=self.config.feature_clip)
        encoded = self.coordinate_encoder(coordinate_tokens)
        coordinate_mean = encoded.mean(dim=2)
        coordinate_rms = encoded.square().mean(dim=2).sqrt()

        row_mean = normalized.mean(dim=-1)
        row_rms = normalized.square().mean(dim=-1).sqrt()
        row_abs = normalized.abs().mean(dim=-1)
        centered_rms = centered.square().mean(dim=-1).sqrt()
        centered_abs = centered.abs().mean(dim=-1)
        dimension_feature = (
            torch.full_like(
                row_mean,
                float(current_x.shape[-1]),
            ).log()
            / 8.0
        )
        scalar_features = torch.stack(
            (row_mean, row_rms, row_abs, centered_rms, centered_abs, dimension_feature),
            dim=-1,
        ).clamp(min=-self.config.feature_clip, max=self.config.feature_clip)
        individual_features = torch.cat((coordinate_mean, coordinate_rms, scalar_features), dim=-1)
        hidden = self.individual_embed(individual_features)
        hidden = self.population_encoder(hidden)
        return self.output_head(hidden)[..., 0]


class MaskedVectorX2YPredictor(nn.Module):
    def __init__(
        self,
        config: MaskedPredictorConfig = MaskedPredictorConfig(),
    ) -> None:
        super().__init__()
        config.validate()
        self.config = config
        self.value_projection = nn.Linear(config.max_dimension, config.d_model, bias=False)
        self.square_projection = nn.Linear(config.max_dimension, config.d_model, bias=False)
        self.mask_projection = nn.Linear(config.max_dimension, config.d_model, bias=False)
        self.scalar_projection = nn.Linear(5, config.d_model)
        self.input_adapter = nn.Sequential(
            nn.Linear(2 * config.max_dimension, config.adapter_rank, bias=False),
            nn.GELU(),
            nn.Linear(config.adapter_rank, config.d_model, bias=False),
        )
        if config.shared_coordinate_hidden:
            self.shared_coordinate_encoder: nn.Module | None = nn.Sequential(
                nn.Linear(5, config.shared_coordinate_hidden),
                nn.GELU(),
                nn.Linear(
                    config.shared_coordinate_hidden,
                    config.shared_coordinate_hidden,
                ),
                nn.GELU(),
            )
            self.shared_projection: nn.Module | None = nn.Sequential(
                nn.Linear(
                    2 * config.shared_coordinate_hidden + 6,
                    config.d_model,
                ),
                nn.GELU(),
                nn.LayerNorm(config.d_model),
            )
            self.masked_gate = nn.Parameter(torch.tensor(config.masked_gate_init))
        else:
            self.shared_coordinate_encoder = None
            self.shared_projection = None
            self.register_parameter("masked_gate", None)
        self.input_mixer = nn.Sequential(
            nn.LayerNorm(config.d_model),
            nn.GELU(),
            nn.Linear(config.d_model, config.d_model),
            nn.GELU(),
            nn.LayerNorm(config.d_model),
        )
        layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.n_heads,
            dim_feedforward=config.ff_multiplier * config.d_model,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.population_encoder = nn.TransformerEncoder(
            layer,
            num_layers=config.n_blocks,
            norm=nn.LayerNorm(config.d_model),
            enable_nested_tensor=False,
        )
        self.output_head = nn.Sequential(
            nn.Linear(config.d_model, config.d_model // 2),
            nn.GELU(),
            nn.Linear(config.d_model // 2, 1),
        )

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def config_dict(self) -> dict[str, object]:
        return asdict(self.config)

    def _pad_and_mask(
        self,
        current_x: Tensor,
        dimension_mask: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        if current_x.ndim != 3:
            raise ValueError("current_x must have shape [batch,population,dimension]")
        if min(current_x.shape) < 1:
            raise ValueError("current_x axes must be non-empty")
        if current_x.shape[-1] > self.config.max_dimension:
            raise ValueError(
                f"input dimension {current_x.shape[-1]} exceeds "
                f"max_dimension={self.config.max_dimension}"
            )
        if not torch.isfinite(current_x).all():
            raise ValueError("current_x contains a non-finite value")

        values = current_x.float()
        batch_size, _, supplied_dimension = values.shape
        padding = self.config.max_dimension - supplied_dimension
        padded = F.pad(values, (0, padding)) if padding else values
        if dimension_mask is None:
            mask = torch.zeros(
                (batch_size, self.config.max_dimension),
                device=values.device,
                dtype=values.dtype,
            )
            mask[:, :supplied_dimension] = 1.0
        else:
            raw_mask = dimension_mask.to(device=values.device)
            if raw_mask.ndim == 1:
                raw_mask = raw_mask[None, :].expand(batch_size, -1)
            if raw_mask.ndim != 2 or raw_mask.shape[0] != batch_size:
                raise ValueError("dimension_mask must have shape [dimension] or [batch,dimension]")
            if raw_mask.shape[-1] == supplied_dimension and padding:
                raw_mask = F.pad(raw_mask, (0, padding))
            if raw_mask.shape[-1] != self.config.max_dimension:
                raise ValueError(
                    f"dimension_mask width must equal input dimension or "
                    f"max_dimension={self.config.max_dimension}"
                )
            mask = raw_mask.to(dtype=values.dtype)
            if not bool(torch.all((mask == 0.0) | (mask == 1.0))):
                raise ValueError("dimension_mask must be binary")
            active = mask.sum(dim=-1)
            if bool(torch.any(active < 1.0)):
                raise ValueError("each dimension_mask row must retain a coordinate")
        return padded * mask[:, None, :], mask

    def forward(
        self,
        current_x: Tensor,
        dimension_mask: Tensor | None = None,
    ) -> Tensor:
        values, mask = self._pad_and_mask(current_x, dimension_mask)
        values = values.clamp(
            min=-self.config.feature_clip,
            max=self.config.feature_clip,
        )
        squared = values.square().clamp(max=self.config.feature_clip)
        active = mask.sum(dim=-1).clamp_min(1.0)
        denominator = active[:, None]
        row_mean = values.sum(dim=-1) / denominator
        row_rms = (squared.sum(dim=-1) / denominator).sqrt()
        row_abs = values.abs().sum(dim=-1) / denominator
        dimension_fraction = active / float(self.config.max_dimension)
        log_dimension = active.log() / math.log(max(self.config.max_dimension, 2))
        scalar_features = torch.stack(
            (
                row_mean,
                row_rms,
                row_abs,
                dimension_fraction[:, None].expand_as(row_mean),
                log_dimension[:, None].expand_as(row_mean),
            ),
            dim=-1,
        )
        mask_features = mask[:, None, :].expand_as(values)
        masked_hidden = (
            self.value_projection(values)
            + self.square_projection(squared)
            + self.mask_projection(mask_features)
            + self.scalar_projection(scalar_features)
            + self.input_adapter(torch.cat((values, squared), dim=-1))
        )
        masked_hidden = masked_hidden + self.input_mixer(masked_hidden)
        if self.shared_coordinate_encoder is None or self.shared_projection is None:
            hidden = masked_hidden
        else:
            population_size = values.shape[1]
            global_rms = (squared.sum(dim=(-2, -1)) / (active * population_size)).sqrt()
            normalized = values / global_rms[:, None, None].clamp_min(1.0e-6)
            population_mean = normalized.mean(dim=1, keepdim=True) * mask[:, None, :]
            centered = (normalized - population_mean) * mask[:, None, :]
            coordinate_tokens = torch.stack(
                (
                    normalized,
                    centered,
                    normalized.abs(),
                    centered.abs(),
                    normalized.square(),
                ),
                dim=-1,
            ).clamp(min=-self.config.feature_clip, max=self.config.feature_clip)
            encoded = self.shared_coordinate_encoder(coordinate_tokens)
            encoded = encoded * mask[:, None, :, None]
            coordinate_mean = encoded.sum(dim=2) / denominator[..., None]
            coordinate_rms = (encoded.square().sum(dim=2) / denominator[..., None]).sqrt()
            normalized_row_mean = normalized.sum(dim=-1) / denominator
            normalized_row_rms = (normalized.square().sum(dim=-1) / denominator).sqrt()
            normalized_row_abs = normalized.abs().sum(dim=-1) / denominator
            centered_rms = (centered.square().sum(dim=-1) / denominator).sqrt()
            centered_abs = centered.abs().sum(dim=-1) / denominator
            shared_scalars = torch.stack(
                (
                    normalized_row_mean,
                    normalized_row_rms,
                    normalized_row_abs,
                    centered_rms,
                    centered_abs,
                    (active.log() / 8.0)[:, None].expand_as(normalized_row_mean),
                ),
                dim=-1,
            ).clamp(min=-self.config.feature_clip, max=self.config.feature_clip)
            shared_hidden = self.shared_projection(
                torch.cat((coordinate_mean, coordinate_rms, shared_scalars), dim=-1)
            )
            if self.masked_gate is None:
                raise AssertionError("hybrid mask gate is unavailable")
            hidden = shared_hidden + self.masked_gate.sigmoid() * masked_hidden
        hidden = self.population_encoder(hidden)
        return self.output_head(hidden)[..., 0]


Predictor = Union[
    PointwiseX2YPredictor,
    CurrentPopulationX2YPredictor,
    MaskedVectorX2YPredictor,
]


def build_predictor(
    architecture: str,
    config: dict[str, object] | None = None,
) -> Predictor:
    raw = {} if config is None else dict(config)
    if architecture == "pointwise_set_mlp":
        return PointwiseX2YPredictor(PointwisePredictorConfig(**raw))
    if architecture == "population_transformer":
        return CurrentPopulationX2YPredictor(PredictorConfig(**raw))
    if architecture == "masked_population_transformer":
        return MaskedVectorX2YPredictor(MaskedPredictorConfig(**raw))
    if architecture == "hybrid_masked_population_transformer":
        raw.setdefault("shared_coordinate_hidden", 64)
        return MaskedVectorX2YPredictor(MaskedPredictorConfig(**raw))
    raise ValueError(f"unknown predictor architecture: {architecture}")
