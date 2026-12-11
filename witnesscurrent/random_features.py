from dataclasses import dataclass
from math import cos, fsum, pi, sin, sqrt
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

    def difference_similarity(self, left, right):
        """Stable direction-difference similarity using this map's frequencies.

        This omits the finite-sample absolute-phase term from the legacy cosine
        query.  It is invariant to a common coordinate translation and returns
        exactly one for a point compared with itself.
        """
        return difference_random_similarity(self.directions, left, right)

    def stable_view(self) -> "StableRandomFeatures":
        return StableRandomFeatures(self.directions)


def difference_random_similarity(directions, left, right):
    left = tuple(float(value) for value in left)
    right = tuple(float(value) for value in right)
    dimension = len(directions[0])
    if len(left) != dimension or len(right) != dimension:
        raise ValueError('input dimension differs from feature map')
    return fsum(
        cos(fsum(weight * (x - y) for weight, x, y in zip(direction, left, right)))
        for direction in directions
    ) / len(directions)


@dataclass(frozen=True)
class StableRandomFeatures:
    """Translation-stable cosine/sine random Fourier features.

    Each sampled frequency contributes both ``cos(w.x)`` and ``sin(w.x)``.
    Their dot product is ``mean(cos(w.(x-y)))``, so the induced kernel is
    exactly a function of the coordinate difference and has unit diagonal in
    exact arithmetic.  The frequency distribution is the same Gaussian
    distribution used by :func:`random_features` and :class:`RBF`.
    """

    directions: tuple[tuple[float, ...], ...]

    def __post_init__(self):
        if not self.directions:
            raise ValueError('random feature map requires at least one direction')
        dimensions = {len(direction) for direction in self.directions}
        if len(dimensions) != 1 or not 1 <= dimensions.pop() <= 128:
            raise ValueError('unsupported random feature shape')

    @property
    def dimension(self) -> int:
        return len(self.directions[0])

    @property
    def count(self) -> int:
        return len(self.directions)

    def transform(self, values):
        values = tuple(float(value) for value in values)
        if len(values) != self.dimension:
            raise ValueError('input dimension differs from feature map')
        factor = sqrt(1.0 / self.count)
        transformed = []
        for direction in self.directions:
            angle = fsum(weight * value for weight, value in zip(direction, values))
            transformed.append(factor * cos(angle))
            transformed.append(factor * sin(angle))
        return tuple(transformed)

    def similarity(self, left, right):
        return difference_random_similarity(self.directions, left, right)


def random_feature_similarity(features, left, right):
    """Dispatch a stable point-pair similarity for either feature-map shape."""
    if isinstance(features, StableRandomFeatures):
        return features.similarity(left, right)
    if isinstance(features, RandomFeatures):
        return features.difference_similarity(left, right)
    raise TypeError('features must be a RandomFeatures or StableRandomFeatures map')


def random_features(dimension, count, bandwidth, seed):
    from .gaussian import RBF
    RBF(bandwidth)
    if not 1 <= dimension <= 128 or not 1 <= count <= 2048:
        raise ValueError('unsupported random feature shape')
    rng = Random(seed)
    return RandomFeatures(tuple(tuple(rng.gauss(0, 1 / bandwidth) for _ in range(dimension))
                                for _ in range(count)),
                          tuple(rng.uniform(0, 2 * pi) for _ in range(count)))


def stable_random_features(dimension, count, bandwidth, seed):
    """Build :class:`StableRandomFeatures` using the existing direction stream."""
    legacy = random_features(dimension, count, bandwidth, seed)
    return StableRandomFeatures(legacy.directions)

