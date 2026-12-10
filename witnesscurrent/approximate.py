from math import fsum
from .split import split


def approximate_mmd(bundle, features):
    a, b = split(len(bundle.rows), bundle.original)
    transformed = tuple(features.transform(r.vector) for r in bundle.rows)
    return fsum((fsum(col[i] for i in a) / len(a) - fsum(col[i] for i in b) / len(b)) ** 2
                for col in zip(*transformed))
