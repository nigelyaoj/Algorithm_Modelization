from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from a2m.io import write_json


def summarize(root: Path, repeats: int) -> list[dict[str, object]]:
    groups = defaultdict(list)
    expected = set()
    for config_path in sorted(root.glob("config_*.json")):
        config = json.loads(config_path.read_text())
        expected.update(
            (r["scenario"], r["suite"], r["dimension"], r["function"], r["repeat"])
            for r in config["tasks"]
        )
    observed = set()
    for path in sorted(root.glob("*/D*/F*/R*/result.json")):
        record = json.loads(path.read_text())
        key = (record["scenario"], record["suite"], record["dimension"], record["function"])
        groups[key].append(record)
        observed.add((*key, record["repeat"]))
    if expected and observed != expected:
        raise ValueError(
            f"Evaluation coverage mismatch: missing={len(expected - observed)}, unexpected={len(observed - expected)}"
        )
    if not groups:
        raise ValueError(f"No evaluation results found in {root}")
    rows = []
    for (scenario, suite, dimension, function), records in sorted(groups.items()):
        if len(records) != repeats or len({r["repeat"] for r in records}) != repeats:
            raise ValueError(
                f"Expected {repeats} distinct runs for {suite} D{dimension} F{function}"
            )
        values = np.array([r["best_raw"] for r in records], dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError(f"Nonfinite results for {suite} D{dimension} F{function}")
        rows.append(
            dict(
                scenario=scenario,
                suite=suite,
                dimension=dimension,
                function=function,
                repeats=repeats,
                mean=float(values.mean()),
                std=float(values.std(ddof=1)) if repeats > 1 else 0.0,
            )
        )
    return rows


def compare_means(rows: list[dict[str, object]], baseline: Path) -> dict[str, dict[str, int]]:
    def key(row: dict[str, object]) -> tuple[str, int, int]:
        return str(row["suite"]), int(row["dimension"]), int(row["function"])

    with baseline.open(newline="") as handle:
        reference_rows = list(csv.DictReader(handle))
    reference = {key(row): float(row["mean"]) for row in reference_rows}
    if len(reference) != len(reference_rows) or reference.keys() != {key(row) for row in rows}:
        raise ValueError(
            f"Baseline must contain one matching mean per function/dimension: {baseline}"
        )
    if not all(np.isfinite(value) for value in reference.values()):
        raise ValueError(f"Nonfinite baseline mean: {baseline}")
    counts = defaultdict(lambda: {"wins": 0, "losses": 0, "ties": 0})
    for row in rows:
        value = float(row["mean"])
        other = reference[key(row)]
        outcome = "wins" if value < other else "losses" if value > other else "ties"
        counts[str(row["suite"])][outcome] += 1
    return dict(counts)


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize per-function evaluation results")
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--baseline", action="append", default=[], metavar="NAME=CSV")
    args = parser.parse_args()
    rows = summarize(args.runs, args.repeats)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} function summaries to {args.out}")
    if args.baseline:
        comparisons = {}
        for entry in args.baseline:
            if "=" not in entry:
                parser.error("--baseline expects NAME=CSV")
            name, path = entry.split("=", 1)
            if not name or name in comparisons:
                parser.error("Baseline names must be nonempty and unique")
            comparisons[name] = compare_means(rows, Path(path))
        write_json(args.out.with_suffix(".wlt.json"), comparisons)
