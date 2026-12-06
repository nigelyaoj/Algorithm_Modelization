from __future__ import annotations

from typing import Any

from .population import A2MContinueRun, run_a2m_continue


def run_a2m(
    *,
    problem: Any,
    checkpoint: Any,
    scenario: str,
    seed: int,
    budget: int,
    generation_cap: int,
    requested_device: str,
) -> A2MContinueRun:

    if scenario.lower() not in {"continuous", "mixed"}:
        raise ValueError(f"Unknown A2M scenario: {scenario!r}")
    return run_a2m_continue(
        problem=problem,
        checkpoint=checkpoint,
        seed=seed,
        budget=budget,
        generation_cap=generation_cap,
        requested_device=requested_device,
    )
