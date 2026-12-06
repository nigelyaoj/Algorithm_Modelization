from __future__ import annotations

import argparse


def parse_ints(raw: str) -> tuple[int, ...]:
    values = tuple(sorted({int(item) for item in raw.split(",") if item.strip()}))
    if not values:
        raise ValueError("integer list must be non-empty")
    return values


def parse_strings(raw: str) -> tuple[str, ...]:
    values = tuple(sorted({item.strip() for item in raw.split(",") if item.strip()}))
    if not values:
        raise ValueError("string list must be non-empty")
    return values


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="A2M experiment")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument(
        "--architecture",
        choices=(
            "pointwise_set_mlp",
            "population_transformer",
            "masked_population_transformer",
            "hybrid_masked_population_transformer",
        ),
        default="population_transformer",
    )
    parser.add_argument("--dimensions", default="20,50,100,200")
    parser.add_argument("--teachers", default="gtde150,gp_logei_ga,projected_lion")
    parser.add_argument(
        "--allow-missing-teacher-groups",
        action="store_true",
        help=(
            "Allow a dimension to use a subset of requested teachers, while still "
            "requiring every requested dimension/function pair to be covered."
        ),
    )
    parser.add_argument("--train-functions", default="1,2,3")
    parser.add_argument("--val-functions", default="4")
    parser.add_argument("--test-functions", default="5")
    parser.add_argument(
        "--split-mode",
        choices=("function", "instance"),
        default="function",
        help="Hold out complete functions or disjoint trajectory instances.",
    )
    parser.add_argument("--runs-per-group", type=int, default=2)
    parser.add_argument("--history-length", type=int, default=5)
    parser.add_argument("--generation-batch-size", type=int, default=16)
    parser.add_argument("--eval-generation-batch-size", type=int, default=16)
    parser.add_argument("--eval-generation-stride", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=20)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--log-every", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=3.0e-4)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--ranking-weight", type=float, default=0.1)
    parser.add_argument("--elite-ranking-weight", type=float, default=0.5)
    parser.add_argument("--elite-k", type=int, default=5)
    parser.add_argument("--target-clip", type=float, default=8.0)
    parser.add_argument("--coordinate-hidden", type=int, default=64)
    parser.add_argument("--pointwise-head-hidden", type=int, default=32)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--n-blocks", type=int, default=2)
    parser.add_argument("--ff-multiplier", type=int, default=4)
    parser.add_argument("--max-dimension", type=int, default=500)
    parser.add_argument("--adapter-rank", type=int, default=8)
    parser.add_argument("--shared-coordinate-hidden", type=int, default=0)
    parser.add_argument("--masked-gate-init", type=float, default=-2.0)
    parser.add_argument("--amp-dtype", choices=("none", "bf16"), default="bf16")
    parser.add_argument("--seed", type=int, default=20260824)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()
