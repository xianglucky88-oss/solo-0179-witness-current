from dataclasses import dataclass


@dataclass(frozen=True)
class Cohorts:
    rows: tuple
    original: tuple[int, ...]
    dimension: int


def cohorts(reference, candidate):
    a, b = tuple(reference), tuple(candidate)
    rows = a + b
    if (min(len(a), len(b)) < 2 or len(rows) > 512
            or len({row.key for row in rows}) != len(rows)
            or len({len(row.vector) for row in rows}) != 1):
        raise ValueError('cohorts require disjoint keys, common dimensions and size 2–512')
    return Cohorts(rows, tuple(range(len(a))), len(rows[0].vector))
