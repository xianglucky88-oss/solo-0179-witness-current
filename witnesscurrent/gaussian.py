from dataclasses import dataclass
from math import exp, isfinite
from .distance import squared_distance


@dataclass(frozen=True)
class RBF:
    bandwidth: float

    def __post_init__(self):
        if not isfinite(self.bandwidth) or not 1e-50 <= self.bandwidth <= 1e50:
            raise ValueError('bandwidth outside supported range')

    def __call__(self, left, right):
        return exp(-0.5 * squared_distance(left, right) / self.bandwidth ** 2)
