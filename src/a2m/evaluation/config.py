from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Paths:
    output: Path


@dataclass(frozen=True)
class SuiteConfig:
    functions: tuple[int, ...]
    dimensions: tuple[int, ...]
    instances: tuple[int, ...] | None = None


@dataclass(frozen=True)
class ExperimentConfig:
    algorithms: tuple[str, ...]
    suite_configs: dict[str, SuiteConfig]
    repeats: tuple[int, ...]
    budget: int
    default_generations: int
    default_population_size: int
    base_seed: int
    device: str
    paths: Paths
    checkpoints: dict[str, Path] = field(default_factory=dict)

    @property
    def suites(self) -> tuple[str, ...]:
        return tuple(self.suite_configs)

    def seed_for(self, function: int, instance: int | None, repeat: int) -> int:
        instance_component = 0 if instance is None else instance * 1_000
        return self.base_seed + function * 100_000 + instance_component + repeat


def parse_int_set(raw: str) -> tuple[int, ...]:
    values: set[int] = set()
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        if "-" in item:
            left, right = item.split("-", 1)
            values.update(range(int(left), int(right) + 1))
        else:
            values.add(int(item))
    return tuple(sorted(values))
