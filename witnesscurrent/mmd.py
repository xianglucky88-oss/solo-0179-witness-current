from math import fsum
from .split import split
from .sums import within, across


def mmd(gram, reference, *, biased=False):
    a, b = split(len(gram), reference)
    values = gram.values
    n, m = len(a), len(b)
    return fsum((within(values, a, biased) / (n * (n if biased else n - 1)),
                 within(values, b, biased) / (m * (m if biased else m - 1)),
                 -2 * across(values, a, b) / (n * m)))
