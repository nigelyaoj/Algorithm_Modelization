from __future__ import annotations

_MIXED_RATIOS = {
    1: 0.70,
    2: 0.50,
    3: 0.40,
    4: 0.40,
    5: 0.70,
    6: 0.20,
    7: 0.60,
    8: 0.20,
    9: 0.15,
    10: 0.20,
    11: 0.40,
    12: 0.30,
    13: 0.60,
    14: 0.60,
    15: 0.20,
    16: 0.40,
    17: 0.40,
    18: 0.30,
    19: 0.20,
    20: 0.20,
    21: 0.15,
    22: 0.15,
    23: 0.40,
    24: 0.40,
}


def mixed_ratio(function_id: int) -> float:

    try:
        return _MIXED_RATIOS[function_id]
    except KeyError as error:
        raise ValueError(f"MVBBOB function id must be in 1..24, got {function_id}") from error


def integer_indices(dimension: int, function_id: int) -> tuple[int, ...]:

    if dimension <= 1:
        return ()
    count = max(1, min(dimension - 1, round(mixed_ratio(function_id) * dimension)))
    indices = list(range(0, dimension, max(1, dimension // count)))[:count]
    indices.extend(i for i in range(dimension) if len(indices) < count and i not in indices)
    return tuple(sorted(indices[:count]))
