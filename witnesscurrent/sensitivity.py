from .gaussian import RBF
from .bandwidth import median_bandwidth
from .hypothesis import permutation_test


def bandwidth_study(bundle, multipliers, *, repetitions=99, seed=0):
    multipliers = tuple(multipliers)
    if not 1 <= len(multipliers) <= 16:
        raise ValueError('expected up to sixteen scales')
    base = median_bandwidth(bundle)
    return tuple((base * k, permutation_test(bundle, RBF(base * k), repetitions=repetitions, seed=seed))
                 for k in multipliers)
