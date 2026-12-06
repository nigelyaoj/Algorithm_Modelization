from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Callable

import numpy as np

from .basic_problem import Basic_Problem

SUPPORTED_DIMENSIONS = (30,)
COMPETITION_TO_SOURCE = (1, *range(3, 31))

_SOURCE_NAMES = {
    1: "Shifted and Rotated Bent Cigar Function",
    3: "Shifted and Rotated Zakharov Function",
    4: "Shifted and Rotated Rosenbrock Function",
    5: "Shifted and Rotated Rastrigin Function",
    6: "Shifted Schaffer F7 Function",
    7: "Shifted and Rotated Lunacek Bi-Rastrigin Function",
    8: "Shifted and Rotated Non-Continuous Rastrigin Function",
    9: "Shifted and Rotated Levy Function",
    10: "Shifted and Rotated Schwefel Function",
    **{number: f"Hybrid Function {number - 10}" for number in range(11, 21)},
    **{number: f"Composition Function {number - 20}" for number in range(21, 31)},
}


def _data_path(file_name: str) -> Path:
    return Path(__file__).resolve().parent / "data" / "cec2026" / file_name


@lru_cache(maxsize=None)
def _load_problem_data(source_number: int, dimension: int):
    matrix_path = _data_path(f"M_{source_number}_D{dimension}.txt")
    shift_path = _data_path(f"shift_data_{source_number}.txt")
    if not matrix_path.is_file():
        raise FileNotFoundError(f"CEC data file not found: {matrix_path}")
    if not shift_path.is_file():
        raise FileNotFoundError(f"CEC data file not found: {shift_path}")

    matrix_data = np.loadtxt(matrix_path, dtype=np.float64)

    if source_number <= 20:
        matrix = matrix_data.reshape(dimension, dimension)
    else:
        matrix = matrix_data.reshape(10, dimension, dimension)

    shift_data = np.atleast_2d(np.loadtxt(shift_path, dtype=np.float64))
    if source_number <= 20:
        shift = shift_data[0, :dimension].reshape(1, dimension)
    else:
        shift = shift_data[:10, :dimension]

    shuffle = None
    if 11 <= source_number <= 20 or source_number in (29, 30):
        shuffle_path = _data_path(f"shuffle_data_{source_number}_D{dimension}.txt")
        if not shuffle_path.is_file():
            raise FileNotFoundError(f"CEC data file not found: {shuffle_path}")
        shuffle_data = np.loadtxt(shuffle_path, dtype=np.int64) - 1
        if source_number in (29, 30):
            shuffle = shuffle_data.reshape(10, dimension)
        else:
            shuffle = shuffle_data.reshape(dimension)

    matrix.setflags(write=False)
    shift.setflags(write=False)
    if shuffle is not None:
        shuffle.setflags(write=False)
    return matrix, shift, shuffle


def _sr(
    x: np.ndarray,
    offset: np.ndarray,
    matrix: np.ndarray,
    rate: float = 1.0,
    *,
    shift: bool = True,
    rotate: bool = True,
) -> np.ndarray:
    z = x - offset if shift else x
    z = z * rate
    return z @ matrix.T if rotate else z


def _sphere(z: np.ndarray) -> np.ndarray:
    return np.sum(z * z, axis=1)


def _elliptic(z: np.ndarray) -> np.ndarray:
    dimension = z.shape[1]
    if dimension == 1:
        return z[:, 0] ** 2
    weights = 10.0 ** (6.0 * np.arange(dimension) / (dimension - 1))
    return np.sum(weights * z * z, axis=1)


def _zakharov(z: np.ndarray) -> np.ndarray:
    indices = np.arange(1, z.shape[1] + 1, dtype=np.float64)
    linear = np.sum(0.5 * indices * z, axis=1)
    return np.sum(z * z, axis=1) + linear**2 + linear**4


def _levy(z: np.ndarray) -> np.ndarray:

    w = 1.0 + (z - 1.0) / 4.0
    first = np.sin(np.pi * w[:, 0]) ** 2
    middle = np.sum(
        (w[:, :-1] - 1.0) ** 2 * (1.0 + 10.0 * np.sin(np.pi * w[:, :-1] + 1.0) ** 2),
        axis=1,
    )
    last = (w[:, -1] - 1.0) ** 2 * (1.0 + np.sin(2.0 * np.pi * w[:, -1]) ** 2)
    return first + middle + last


def _bent_cigar(z: np.ndarray) -> np.ndarray:
    return z[:, 0] ** 2 + 1.0e6 * np.sum(z[:, 1:] ** 2, axis=1)


def _discus(z: np.ndarray) -> np.ndarray:
    return 1.0e6 * z[:, 0] ** 2 + np.sum(z[:, 1:] ** 2, axis=1)


def _rosenbrock(z: np.ndarray) -> np.ndarray:
    z = z + 1.0
    return np.sum(
        100.0 * (z[:, :-1] ** 2 - z[:, 1:]) ** 2 + (z[:, :-1] - 1.0) ** 2,
        axis=1,
    )


def _schaffer_f7(z: np.ndarray) -> np.ndarray:
    radius = np.sqrt(z[:, :-1] ** 2 + z[:, 1:] ** 2)
    terms = np.sqrt(radius) * (1.0 + np.sin(50.0 * radius**0.2) ** 2)
    return np.mean(terms, axis=1) ** 2


def _ackley(z: np.ndarray) -> np.ndarray:
    return (
        np.e
        - 20.0 * np.exp(-0.2 * np.sqrt(np.mean(z * z, axis=1)))
        - np.exp(np.mean(np.cos(2.0 * np.pi * z), axis=1))
        + 20.0
    )


def _weierstrass(z: np.ndarray) -> np.ndarray:
    k = np.arange(21, dtype=np.float64)
    a = 0.5**k
    b = 3.0**k
    values = np.sum(
        a.reshape(1, 1, -1) * np.cos(2.0 * np.pi * b.reshape(1, 1, -1) * (z[:, :, None] + 0.5)),
        axis=2,
    )
    baseline = np.sum(a * np.cos(2.0 * np.pi * b * 0.5))
    return np.sum(values, axis=1) - z.shape[1] * baseline


def _griewank(z: np.ndarray) -> np.ndarray:
    indices = np.sqrt(np.arange(1, z.shape[1] + 1, dtype=np.float64))
    return 1.0 + np.sum(z * z, axis=1) / 4000.0 - np.prod(np.cos(z / indices), axis=1)


def _rastrigin(z: np.ndarray) -> np.ndarray:
    return np.sum(z * z - 10.0 * np.cos(2.0 * np.pi * z) + 10.0, axis=1)


def _schwefel(z: np.ndarray) -> np.ndarray:
    z = z + 420.9687462275036
    values = -z * np.sin(np.sqrt(np.abs(z)))

    above = z > 500.0
    wrapped_above = 500.0 - np.fmod(z, 500.0)
    values = np.where(
        above,
        -wrapped_above * np.sin(np.sqrt(wrapped_above)) + ((z - 500.0) / 100.0) ** 2 / z.shape[1],
        values,
    )

    below = z < -500.0
    mod_below = np.fmod(np.abs(z), 500.0)
    values = np.where(
        below,
        -(-500.0 + mod_below) * np.sin(np.sqrt(500.0 - mod_below))
        + ((z + 500.0) / 100.0) ** 2 / z.shape[1],
        values,
    )
    return np.sum(values, axis=1) + 418.9828872724338 * z.shape[1]


def _katsuura(z: np.ndarray) -> np.ndarray:
    powers = 2.0 ** np.arange(1, 33, dtype=np.float64)
    scaled = z[:, :, None] * powers.reshape(1, 1, -1)
    fractions = np.sum(
        np.abs(scaled - np.floor(scaled + 0.5)) / powers.reshape(1, 1, -1),
        axis=2,
    )
    indices = np.arange(1, z.shape[1] + 1, dtype=np.float64)
    product = np.prod(
        (1.0 + indices * fractions) ** (10.0 / z.shape[1] ** 1.2),
        axis=1,
    )
    scale = 10.0 / z.shape[1] ** 2
    return scale * (product - 1.0)


def _bi_rastrigin(
    x: np.ndarray,
    offset: np.ndarray,
    matrix: np.ndarray | None,
    *,
    shift: bool,
    rotate: bool,
) -> np.ndarray:
    dimension = x.shape[1]
    mu0 = 2.5
    d = 1.0
    s = 1.0 - 1.0 / (2.0 * np.sqrt(dimension + 20.0) - 8.2)
    mu1 = -np.sqrt((mu0**2 - d) / s)

    y = (x - offset if shift else x) * 0.1
    z = 2.0 * y
    z = np.where(offset < 0.0, -z, z)
    shifted = z + mu0
    basin0 = np.sum((shifted - mu0) ** 2, axis=1)
    basin1 = d * dimension + s * np.sum((shifted - mu1) ** 2, axis=1)
    phase = z @ matrix.T if rotate else z
    return np.minimum(basin0, basin1) + 10.0 * (
        dimension - np.sum(np.cos(2.0 * np.pi * phase), axis=1)
    )


def _griewank_rosenbrock(z: np.ndarray) -> np.ndarray:
    z = z + 1.0
    following = np.roll(z, -1, axis=1)
    value = 100.0 * (z * z - following) ** 2 + (z - 1.0) ** 2
    return np.sum(value * value / 4000.0 - np.cos(value) + 1.0, axis=1)


def _expanded_schaffer6(z: np.ndarray) -> np.ndarray:
    following = np.roll(z, -1, axis=1)
    radius2 = z * z + following * following
    return np.sum(
        0.5 + (np.sin(np.sqrt(radius2)) ** 2 - 0.5) / (1.0 + 0.001 * radius2) ** 2,
        axis=1,
    )


def _happycat(z: np.ndarray) -> np.ndarray:
    z = z - 1.0
    radius2 = np.sum(z * z, axis=1)
    total = np.sum(z, axis=1)
    return np.abs(radius2 - z.shape[1]) ** 0.25 + (0.5 * radius2 + total) / z.shape[1] + 0.5


def _hgbat(z: np.ndarray) -> np.ndarray:
    z = z - 1.0
    radius2 = np.sum(z * z, axis=1)
    total = np.sum(z, axis=1)
    return np.sqrt(np.abs(radius2**2 - total**2)) + (0.5 * radius2 + total) / z.shape[1] + 0.5


_HYBRID_SPECS = {
    11: ((0.2, 0.4, 0.4), ("zakharov", "rosenbrock", "rastrigin")),
    12: ((0.3, 0.3, 0.4), ("elliptic", "schwefel", "bent_cigar")),
    13: ((0.3, 0.3, 0.4), ("bent_cigar", "rosenbrock", "bi_rastrigin")),
    14: ((0.2, 0.2, 0.2, 0.4), ("elliptic", "ackley", "schaffer_f7", "rastrigin")),
    15: ((0.2, 0.2, 0.3, 0.3), ("bent_cigar", "hgbat", "rastrigin", "rosenbrock")),
    16: ((0.2, 0.2, 0.3, 0.3), ("expanded_schaffer6", "hgbat", "rosenbrock", "schwefel")),
    17: (
        (0.1, 0.2, 0.2, 0.2, 0.3),
        ("katsuura", "ackley", "griewank_rosenbrock", "schwefel", "rastrigin"),
    ),
    18: ((0.2, 0.2, 0.2, 0.2, 0.2), ("elliptic", "ackley", "rastrigin", "hgbat", "discus")),
    19: (
        (0.2, 0.2, 0.2, 0.2, 0.2),
        ("bent_cigar", "rastrigin", "griewank_rosenbrock", "weierstrass", "expanded_schaffer6"),
    ),
    20: (
        (0.1, 0.1, 0.2, 0.2, 0.2, 0.2),
        ("hgbat", "katsuura", "ackley", "rastrigin", "schwefel", "schaffer_f7"),
    ),
}


def _hybrid_component(
    name: str,
    segment: np.ndarray,
    offset: np.ndarray,
    schaffer_workspace: np.ndarray,
) -> np.ndarray:
    if name == "zakharov":
        return _zakharov(segment)
    if name == "rosenbrock":
        return _rosenbrock(segment * 0.02048)
    if name == "rastrigin":
        return _rastrigin(segment * 0.0512)
    if name == "elliptic":
        return _elliptic(segment)
    if name == "schwefel":
        return _schwefel(segment * 10.0)
    if name == "bent_cigar":
        return _bent_cigar(segment)
    if name == "bi_rastrigin":
        return _bi_rastrigin(
            segment,
            offset[: segment.shape[1]],
            None,
            shift=False,
            rotate=False,
        )
    if name == "ackley":
        return _ackley(segment)
    if name == "schaffer_f7":
        return _schaffer_f7(schaffer_workspace[:, : segment.shape[1]])
    if name == "hgbat":
        return _hgbat(segment * 0.05)
    if name == "expanded_schaffer6":
        return _expanded_schaffer6(segment)
    if name == "katsuura":
        return _katsuura(segment * 0.05)
    if name == "griewank_rosenbrock":
        return _griewank_rosenbrock(segment * 0.05)
    if name == "discus":
        return _discus(segment)
    if name == "weierstrass":
        return _weierstrass(segment * 0.005)
    raise ValueError(f"Unknown hybrid component: {name}")


def _evaluate_hybrid(
    source_number: int,
    x: np.ndarray,
    offset: np.ndarray,
    matrix: np.ndarray,
    shuffle: np.ndarray,
) -> np.ndarray:
    ratios, component_names = _HYBRID_SPECS[source_number]
    dimension = x.shape[1]
    lengths = [int(np.ceil(ratio * dimension)) for ratio in ratios[:-1]]
    lengths.append(dimension - sum(lengths))

    transformed = _sr(x, offset, matrix)
    shuffled = transformed[:, shuffle]
    values = np.zeros(x.shape[0], dtype=np.float64)
    start = 0
    for length, name in zip(lengths, component_names):
        segment = shuffled[:, start : start + length]
        values += _hybrid_component(name, segment, offset, shuffled)
        start += length
    return values


_COMPOSITION_SPECS = {
    21: (
        (10, 20, 30),
        (0, 100, 200),
        (("rosenbrock", 1.0), ("elliptic", 1.0e-6), ("rastrigin", 1.0)),
    ),
    22: ((10, 20, 30), (0, 100, 200), (("rastrigin", 1.0), ("griewank", 10.0), ("schwefel", 1.0))),
    23: (
        (10, 20, 30, 40),
        (0, 100, 200, 300),
        (("rosenbrock", 1.0), ("ackley", 10.0), ("schwefel", 1.0), ("rastrigin", 1.0)),
    ),
    24: (
        (10, 20, 30, 40),
        (0, 100, 200, 300),
        (("ackley", 10.0), ("elliptic", 1.0e-6), ("griewank", 10.0), ("rastrigin", 1.0)),
    ),
    25: (
        (10, 20, 30, 40, 50),
        (0, 100, 200, 300, 400),
        (
            ("rastrigin", 10.0),
            ("happycat", 1.0),
            ("ackley", 10.0),
            ("discus", 1.0e-6),
            ("rosenbrock", 1.0),
        ),
    ),
    26: (
        (10, 20, 20, 30, 40),
        (0, 100, 200, 300, 400),
        (
            ("expanded_schaffer6", 5.0e-4),
            ("schwefel", 1.0),
            ("griewank", 10.0),
            ("rosenbrock", 1.0),
            ("rastrigin", 10.0),
        ),
    ),
    27: (
        (10, 20, 30, 40, 50, 60),
        (0, 100, 200, 300, 400, 500),
        (
            ("hgbat", 10.0),
            ("rastrigin", 10.0),
            ("schwefel", 2.5),
            ("bent_cigar", 1.0e-26),
            ("elliptic", 1.0e-6),
            ("expanded_schaffer6", 5.0e-4),
        ),
    ),
    28: (
        (10, 20, 30, 40, 50, 60),
        (0, 100, 200, 300, 400, 500),
        (
            ("ackley", 10.0),
            ("griewank", 10.0),
            ("discus", 1.0e-6),
            ("rosenbrock", 1.0),
            ("happycat", 1.0),
            ("expanded_schaffer6", 5.0e-4),
        ),
    ),
    29: ((10, 30, 50), (0, 100, 200), (("hybrid5", 1.0), ("hybrid6", 1.0), ("hybrid7", 1.0))),
    30: ((10, 30, 50), (0, 100, 200), (("hybrid5", 1.0), ("hybrid8", 1.0), ("hybrid9", 1.0))),
}


def _composition_component(
    name: str,
    x: np.ndarray,
    offset: np.ndarray,
    matrix: np.ndarray,
    shuffle: np.ndarray | None,
) -> np.ndarray:
    if name.startswith("hybrid"):
        if shuffle is None:
            raise ValueError(f"Shuffle data are required by {name}")
        hybrid_number = 10 + int(name.removeprefix("hybrid"))
        return _evaluate_hybrid(hybrid_number, x, offset, matrix, shuffle)
    if name == "rosenbrock":
        return _rosenbrock(_sr(x, offset, matrix, 0.02048))
    if name == "elliptic":
        return _elliptic(_sr(x, offset, matrix))
    if name == "rastrigin":
        return _rastrigin(_sr(x, offset, matrix, 0.0512))
    if name == "griewank":
        return _griewank(_sr(x, offset, matrix, 6.0))
    if name == "schwefel":
        return _schwefel(_sr(x, offset, matrix, 10.0))
    if name == "ackley":
        return _ackley(_sr(x, offset, matrix))
    if name == "happycat":
        return _happycat(_sr(x, offset, matrix, 0.05))
    if name == "discus":
        return _discus(_sr(x, offset, matrix))
    if name == "expanded_schaffer6":
        return _expanded_schaffer6(_sr(x, offset, matrix))
    if name == "hgbat":
        return _hgbat(_sr(x, offset, matrix, 0.05))
    if name == "bent_cigar":
        return _bent_cigar(_sr(x, offset, matrix))
    raise ValueError(f"Unknown composition component: {name}")


def _composition_weights(
    x: np.ndarray,
    offsets: np.ndarray,
    deltas: tuple[int, ...],
) -> np.ndarray:
    count = len(deltas)
    distance = np.sum((x[:, None, :] - offsets[None, :count, :]) ** 2, axis=2)
    weights = np.empty_like(distance)
    nonzero = distance != 0.0
    delta = np.asarray(deltas, dtype=np.float64).reshape(1, -1)
    with np.errstate(over="ignore", under="ignore", divide="ignore"):
        weights[nonzero] = distance[nonzero] ** -0.5 * np.exp(
            (-distance / (2.0 * x.shape[1] * delta**2))[nonzero]
        )
    weights[~nonzero] = 1.0e99
    underflow = np.max(weights, axis=1) == 0.0
    weights[underflow] = 1.0
    return weights / np.sum(weights, axis=1, keepdims=True)


def _evaluate_composition(
    source_number: int,
    x: np.ndarray,
    offsets: np.ndarray,
    matrices: np.ndarray,
    shuffles: np.ndarray | None,
) -> np.ndarray:
    deltas, biases, components = _COMPOSITION_SPECS[source_number]
    component_values = []
    for index, (name, scale) in enumerate(components):
        shuffle = None if shuffles is None else shuffles[index]
        value = _composition_component(name, x, offsets[index], matrices[index], shuffle)
        component_values.append(scale * value + biases[index])
    fit = np.stack(component_values, axis=1)
    weights = _composition_weights(x, offsets, deltas)
    return np.sum(weights * fit, axis=1)


class CEC2026Problem(Basic_Problem):
    YEAR = 2026

    def __init__(self, problem_number: int, dimension: int = 30):
        if problem_number < 1 or problem_number > len(COMPETITION_TO_SOURCE):
            raise ValueError(
                f"CEC {self.YEAR} SOP problem number must be in 1..29; got F{problem_number}."
            )
        if dimension not in SUPPORTED_DIMENSIONS:
            raise ValueError(
                f"CEC {self.YEAR} SOP competition problems are defined for D=30; got D={dimension}."
            )

        self.func_num = problem_number
        self.source_func_num = COMPETITION_TO_SOURCE[problem_number - 1]
        self.cec2017_func_num = self.source_func_num
        self.problem_name = f"F{problem_number}"
        self.source_problem_name = f"CEC2017 F{self.source_func_num}"
        self.nx = dimension
        self.D = dimension
        self.lb = -100.0
        self.ub = 100.0
        self.optimum = 100.0 * self.source_func_num
        self.bias = self.optimum
        self.T1 = 0.0

        self.M, self.OShift, self.SS = _load_problem_data(self.source_func_num, dimension)
        self.O = self.OShift.reshape(-1)
        if self.source_func_num == 9:
            self.opt = self.OShift[0] + np.linalg.solve(
                self.M, np.ones(dimension, dtype=np.float64)
            )
        else:
            self.opt = self.OShift[0].copy()

    def __str__(self) -> str:
        name = _SOURCE_NAMES[self.source_func_num]
        return (
            f"F{self.func_num}: {name} (CEC {self.YEAR}; original CEC2017 F{self.source_func_num})"
        )

    def _evaluate_source(self, x: np.ndarray) -> np.ndarray:
        source = self.source_func_num
        offset = self.OShift[0]
        if source == 1:
            value = _bent_cigar(_sr(x, offset, self.M))
        elif source == 3:
            value = _zakharov(_sr(x, offset, self.M))
        elif source == 4:
            value = _rosenbrock(_sr(x, offset, self.M, 0.02048))
        elif source == 5:
            value = _rastrigin(_sr(x, offset, self.M, 0.0512))
        elif source == 6:
            value = _schaffer_f7(x - offset)
        elif source == 7:
            value = _bi_rastrigin(x, offset, self.M, shift=True, rotate=True)
        elif source == 8:
            value = _rastrigin(_sr(x, offset, self.M, 0.0512))
        elif source == 9:
            value = _levy(_sr(x, offset, self.M))
        elif source == 10:
            value = _schwefel(_sr(x, offset, self.M, 10.0))
        elif 11 <= source <= 20:
            value = _evaluate_hybrid(source, x, offset, self.M, self.SS)
        else:
            value = _evaluate_composition(source, x, self.OShift, self.M, self.SS)
        return value + self.optimum

    def func(self, x: np.ndarray) -> np.ndarray:
        values = np.asarray(x, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != self.nx:
            raise ValueError(f"Expected an array with shape (n, {self.nx}); got {values.shape}.")
        return self._evaluate_source(values)


def build_problem_classes(
    base_class: type[CEC2026Problem], module_name: str
) -> dict[int, type[CEC2026Problem]]:

    classes: dict[int, type[CEC2026Problem]] = {}

    def make_init(number: int) -> Callable:
        def __init__(self, dimension: int = 30):
            base_class.__init__(self, number, dimension)

        return __init__

    for number, source_number in enumerate(COMPETITION_TO_SOURCE, start=1):
        cls = type(
            f"F{number}",
            (base_class,),
            {
                "__module__": module_name,
                "__doc__": (
                    f"Competition problem F{number}; wraps original "
                    f"CEC2017 F{source_number} ({_SOURCE_NAMES[source_number]})."
                ),
                "__init__": make_init(number),
            },
        )
        classes[number] = cls
    return classes


_PROBLEM_CLASSES = build_problem_classes(CEC2026Problem, __name__)
globals().update({cls.__name__: cls for cls in _PROBLEM_CLASSES.values()})


def create_cec2026_problem(problem_number: int, dimension: int = 30):

    try:
        problem_class = _PROBLEM_CLASSES[problem_number]
    except KeyError as error:
        raise ValueError(f"Invalid problem number: {problem_number}. Must be 1-29.") from error
    return problem_class(dimension)


__all__ = [
    "CEC2026Problem",
    "COMPETITION_TO_SOURCE",
    "SUPPORTED_DIMENSIONS",
    "create_cec2026_problem",
    *(f"F{number}" for number in range(1, 30)),
]
