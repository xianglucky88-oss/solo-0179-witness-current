from dataclasses import dataclass
from math import fsum, isfinite
from .split import split


@dataclass(frozen=True)
class WitnessPoint:
    value: float
    reference_mean: float
    candidate_mean: float


def witness(bundle, kernel, query):
    query = tuple(map(float, query))
    if len(query) != bundle.dimension or any(not isfinite(v) or abs(v) > 1e50 for v in query):
        raise ValueError('invalid witness query')
    a, b = split(len(bundle.rows), bundle.original)
    scores = tuple(float(kernel(query, row.vector)) for row in bundle.rows)
    if any(not isfinite(v) or abs(v) > 1e110 for v in scores):
        raise ValueError('kernel returned an unsupported value')
    left, right = (fsum(scores[i] for i in g) / len(g) for g in (a, b))
    return WitnessPoint(left - right, left, right)
