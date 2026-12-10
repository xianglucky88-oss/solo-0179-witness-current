def tail_probability(observed, distribution, *, exact):
    tolerance = 1e-12 * max(abs(observed), max(map(abs, distribution)), 1e-300)
    extreme = sum(v >= observed - tolerance for v in distribution)
    adjustment = int(not exact)
    return (extreme + adjustment) / (len(distribution) + adjustment)
