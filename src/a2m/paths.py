from __future__ import annotations

from pathlib import Path

RELEASE_ROOT = Path(__file__).resolve().parents[2]


def checkpoint_path(scenario: str) -> Path:
    if scenario not in {"continuous", "mixed", "surrogate"}:
        raise ValueError(f"Unknown checkpoint: {scenario}")
    path = RELEASE_ROOT / "checkpoints" / f"{scenario}.pt"
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    return path
