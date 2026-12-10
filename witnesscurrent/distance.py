from math import fsum


def squared_distance(a, b):
    if len(a) != len(b):
        raise ValueError('embedding dimensions differ')
    return fsum((x - y) ** 2 for x, y in zip(a, b))
