from itertools import combinations
from math import sqrt
from statistics import median
from .distance import squared_distance


def median_bandwidth(bundle):
    distances = [d for a, b in combinations(bundle.rows, 2)
                 if (d := squared_distance(a.vector, b.vector)) > 0]
    if not distances:
        raise ValueError('identical observations do not define a positive bandwidth')
    return sqrt(median(distances))
