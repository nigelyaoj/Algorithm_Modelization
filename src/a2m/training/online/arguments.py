from __future__ import annotations

import argparse
import math

from a2m.data.mixed_variable import (
    VARIABLE_MODES,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train a history-Transformer POM mutation operator on shifted TF1-TF5. "
            "The proposal uses V=S@X or the residual V=(I+S)@X, with configurable "
            "crossover and fixed greedy selection."
        )
    )
    parser.add_argument("--out-dir", required=True)
    parser.add_argument(
        "--initialize-model",
        default="",
        help=(
            "Load model weights from a supervised X-mask checkpoint while "
            "always constructing a fresh MetaGBT optimizer."
        ),
    )
    parser.add_argument(
        "--initialize-fresh-learned-crossover",
        action="store_true",
        help=(
            "Initialize every shared History-POM parameter from a supervised "
            "no-crossover checkpoint while retaining the deterministic scratch "
            "initialization of the learned crossover head. This is intentionally "
            "the only supported model-config mismatch."
        ),
    )
    parser.add_argument(
        "--reset-operator-head-after-initialize",
        action="store_true",
        help=(
            "After loading supervised weights, restore Q/K projections and "
            "head_mix to the exact same-seed scratch initialization."
        ),
    )
    parser.add_argument("--functions", default="1-5")
    parser.add_argument(
        "--variable-mode",
        choices=VARIABLE_MODES,
        default="continuous",
        help="continuous preserves TF1-TF5; mixed-integer trains on MV-TF1-MV-TF5.",
    )
    parser.add_argument(
        "--dimensions",
        default="20,50,100,200",
        help="Comma-separated dimensions included in every Adam update.",
    )
    parser.add_argument(
        "--dimension-loss-weights",
        default="",
        help=(
            "Optional comma-separated DIM:WEIGHT entries. Empty means equal "
            "weight for every training dimension."
        ),
    )
    parser.add_argument("--population-size", type=int, default=100)
    parser.add_argument("--history-length", type=int, default=5)
    parser.add_argument("--outer-epochs", type=int, default=100)
    parser.add_argument("--inner-generations", type=int, default=100)
    parser.add_argument("--global-tasks-per-function", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=1.0e-4)
    parser.add_argument("--diversity-weight", type=float, default=0.005)
    parser.add_argument("--denominator-floor", type=float, default=1.0e-8)
    parser.add_argument("--grad-clip", type=float, default=10.0)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--n-heads", type=int, default=8)
    parser.add_argument("--encoder-blocks", type=int, default=4)
    parser.add_argument("--decoder-blocks", type=int, default=3)
    parser.add_argument("--ff-multiplier", type=int, default=4)
    parser.add_argument("--operator-attention-heads", type=int, default=8)
    parser.add_argument("--operator-attention-head-dim", type=int, default=32)
    parser.add_argument(
        "--operator-qk-activation",
        choices=("layer_norm", "tanh"),
        default="layer_norm",
        help="Activation after operator Q/K projections; tanh matches POM.",
    )
    parser.add_argument(
        "--history-alignment",
        choices=("per_generation_rank", "current_individual"),
        default="per_generation_rank",
    )
    parser.add_argument(
        "--fitness-feature-style",
        choices=("normalized_rank_zscore", "pom_standardized"),
        default="normalized_rank_zscore",
    )
    parser.add_argument(
        "--use-population-position-embedding",
        action="store_true",
    )
    parser.add_argument(
        "--use-population-geometry-features",
        action="store_true",
        help=(
            "Add dimension-independent X geometry: normalized Gram rows and "
            "pairwise distances for every historical population."
        ),
    )
    parser.add_argument(
        "--use-population-coordinate-features",
        action="store_true",
        help=(
            "Add RMS-normalized, zero-padded X coordinates together with an "
            "explicit true-dimension mask."
        ),
    )
    parser.add_argument(
        "--use-population-coordinate-set-features",
        action="store_true",
        help=(
            "Use a dimension-free shared per-coordinate encoder followed by "
            "symmetric mean/RMS pooling."
        ),
    )
    parser.add_argument("--coordinate-feature-dim", type=int, default=500)
    parser.add_argument("--coordinate-feature-gate-init", type=float, default=0.01)
    parser.add_argument("--coordinate-set-hidden-dim", type=int, default=32)
    parser.add_argument("--coordinate-set-feature-clip", type=float, default=8.0)
    parser.add_argument(
        "--coordinate-set-fusion-gate",
        action="store_true",
        help=(
            "Apply a learned per-token, per-channel sigmoid gate to the "
            "dimension-free coordinate-set feature before input fusion."
        ),
    )
    parser.add_argument("--coordinate-set-gate-init", type=float, default=0.5)
    parser.add_argument("--mutation-mask-keep-probability", type=float, default=0.5)
    parser.add_argument(
        "--residual-operator",
        action="store_true",
        help=(
            "Use the parameter-free residual dense operator V=(I+S)@X=X+S@X. "
            "The default remains V=S@X for checkpoint compatibility."
        ),
    )
    parser.add_argument(
        "--fixed-crossover-probability",
        type=float,
        default=0.0,
        help=(
            "Probability that a coordinate is copied from V=S@X. Zero keeps "
            "the historical no-crossover behavior where all coordinates use V."
        ),
    )
    parser.add_argument(
        "--learned-crossover",
        action="store_true",
        help="Use the released POM learned-CR hard Gumbel crossover.",
    )
    parser.add_argument("--crossover-hidden-dim", type=int, default=4)
    parser.add_argument("--gumbel-temperature", type=float, default=1.0)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--amp-dtype", choices=("none", "bf16"), default="bf16")
    parser.add_argument("--seed", type=int, default=20260814)
    parser.add_argument("--log-every-generations", type=int, default=25)
    parser.add_argument("--save-every-outer", type=int, default=25)
    return parser.parse_args()


def parse_function_ids(raw: str) -> tuple[int, ...]:
    values: set[int] = set()
    for item in raw.split(","):
        token = item.strip()
        if "-" in token:
            start, stop = (int(value) for value in token.split("-", 1))
            values.update(range(start, stop + 1))
        elif token:
            values.add(int(token))
    result = tuple(sorted(values))
    if not result:
        raise ValueError("functions cannot be empty")
    return result


def parse_dimensions(raw: str) -> tuple[int, ...]:
    dimensions = tuple(sorted({int(item.strip()) for item in raw.split(",") if item.strip()}))
    if not dimensions or min(dimensions) < 2:
        raise ValueError("dimensions must contain integers of at least two")
    return dimensions


def parse_dimension_loss_weights(
    raw: str,
    *,
    dimensions: tuple[int, ...],
) -> dict[int, float]:
    if not raw.strip():
        return {dim: 1.0 for dim in dimensions}
    weights: dict[int, float] = {}
    for item in raw.split(","):
        token = item.strip()
        if not token:
            continue
        dim_raw, weight_raw = token.split(":", 1)
        dim = int(dim_raw)
        weight = float(weight_raw)
        if dim in weights:
            raise ValueError(f"duplicate dimension loss weight for D{dim}")
        if not math.isfinite(weight) or weight <= 0.0:
            raise ValueError("dimension loss weights must be finite and positive")
        weights[dim] = weight
    if set(weights) != set(dimensions):
        raise ValueError("dimension loss weights must cover every training dimension exactly")
    return weights
