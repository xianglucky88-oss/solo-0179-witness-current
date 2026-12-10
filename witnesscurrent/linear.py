from math import fsum


def linear(left, right):
    if len(left) != len(right):
        raise ValueError('embedding dimensions differ')
    return fsum(a * b for a, b in zip(left, right))
