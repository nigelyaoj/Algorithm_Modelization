from __future__ import annotations

import argparse


def parse_dimensions(raw: str) -> tuple[int, ...]:
    dimensions = tuple(sorted({int(item.strip()) for item in raw.split(",") if item.strip()}))
    if not dimensions or min(dimensions) < 2:
        raise ValueError("expected-dimensions must contain integers of at least two")
    return dimensions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Supervise Coordinate-Set History-POM from three R0 teachers, "
            "including the learned crossover head."
        )
    )
    parser.add_argument("--train-manifest", required=True)
    parser.add_argument(
        "--val-manifest",
        default="",
        help="Optional held-out manifest. Empty means all trajectories train the model.",
    )
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--initialize-model", default="")
    parser.add_argument("--resume", default="")
    parser.add_argument(
        "--model-profile",
        choices=(
            "coordinate_set_gate_learned_crossover_v1",
            "coordinate_set_gate_learned_crossover_100m_v1",
            "xmask_no_crossover_v2",
            "legacy_sota_no_crossover",
        ),
        default="coordinate_set_gate_learned_crossover_v1",
        help=(
            "Explicit architecture contract. legacy_sota_no_crossover exactly "
            "matches the 7,515,912-parameter TF1-TF5 D10 scratch SOTA model."
        ),
    )
    parser.add_argument("--model-dim", type=int, default=200)
    parser.add_argument(
        "--expected-dimensions",
        default="20,50,100,200",
        help="Exact comma-separated dimension coverage required in both manifests.",
    )
    parser.add_argument(
        "--expected-repeats",
        default="0",
        help="Exact teacher repeat ids. This experiment is locked to R0.",
    )
    parser.add_argument(
        "--expected-teachers",
        default="gtde150,gp_logei_ga,projected_lion",
    )
    parser.add_argument(
        "--allow-teacher-subset",
        action="store_true",
        help=(
            "Allow an explicitly declared non-empty subset of the supported teachers. "
            "Without this flag the original three-teacher contract remains locked."
        ),
    )
    parser.add_argument("--per-gpu-batch", type=int, default=640)
    parser.add_argument(
        "--gradient-accumulation-steps",
        type=int,
        default=1,
        help=(
            "Accumulate this many micro-batches before each optimizer step. "
            "The loss is sample-weighted so the update matches a single "
            "larger batch, including the final partial batch."
        ),
    )
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--cache-problems", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=8.0e-5)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument("--max-val-batches", type=int, default=50)
    parser.add_argument("--checkpoint-every", type=int, default=250)
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--amp-dtype", choices=("none", "bf16"), default="bf16")
    parser.add_argument("--seed", type=int, default=20260814)
    parser.add_argument(
        "--supervision-mask",
        choices=("crossover", "all", "accepted-crossover"),
        default="crossover",
    )
    parser.add_argument(
        "--residual-operator",
        action="store_true",
        help=(
            "Train the residual operator V=(I+S)@X. The supervision loss then "
            "matches S@X directly to the GTDE pre-crossover delta V_GTDE-X."
        ),
    )
    parser.add_argument(
        "--candidate-loss-weight",
        type=float,
        default=0.25,
        help="Auxiliary post-crossover candidate imitation weight.",
    )
    return parser.parse_args()
