from dataclasses import dataclass
from math import cos, pi, sqrt
from random import Random


@dataclass(frozen=True)
class RandomFeatures:
    directions: tuple
    phase: tuple

    def transform(self, values):
        if len(values) != len(self.directions[0]):
            raise ValueError('input dimension differs from feature map')
        factor = sqrt(2 / len(self.phase))
        return tuple(factor * cos(sum(a * b for a, b in zip(w, values)) + offset)
                     for w, offset in zip(self.directions, self.phase))


def random_features(dimension, count, bandwidth, seed):
    from .gaussian import RBF
    RBF(bandwidth)
    if not 1 <= dimension <= 128 or not 1 <= count <= 2048:
        raise ValueError('unsupported random feature shape')
    rng = Random(seed)
    return RandomFeatures(tuple(tuple(rng.gauss(0, 1 / bandwidth) for _ in range(dimension))
                                for _ in range(count)),
                          tuple(rng.uniform(0, 2 * pi) for _ in range(count)))
