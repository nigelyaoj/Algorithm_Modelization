from __future__ import annotations


def option_arguments(options: dict[str, object]) -> list[str]:
    arguments = []
    for name, value in options.items():
        flag = "--" + name.replace("_", "-")
        if value is True:
            arguments.append(flag)
        elif value is not False and value is not None:
            arguments.extend((flag, str(value)))
    return arguments


def parse_int_set(raw: str) -> tuple[int, ...]:
    values: set[int] = set()
    for chunk in raw.split(","):
        item = chunk.strip()
        if not item:
            continue
        if "-" in item:
            left, right = item.split("-", maxsplit=1)
            start, end = int(left), int(right)
            if end < start:
                raise ValueError(f"descending integer range: {item}")
            values.update(range(start, end + 1))
        else:
            values.add(int(item))
    if not values:
        raise ValueError("integer set must not be empty")
    return tuple(sorted(values))
