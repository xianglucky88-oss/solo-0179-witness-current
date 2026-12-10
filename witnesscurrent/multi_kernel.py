from math import fsum, isfinite


def kernel_mixture(kernels, weights):
    kernels, weights = tuple(kernels), tuple(weights)
    if (not 1 <= len(kernels) <= 32 or len(kernels) != len(weights)
            or any(not isfinite(w) or w < 0 for w in weights) or not any(weights)):
        raise ValueError('invalid kernel mixture')
    unit = tuple(w / max(weights) for w in weights)
    total = fsum(unit)

    def compute(a, b):
        return fsum(w / total * k(a, b) for k, w in zip(kernels, unit) if w)
    return compute
