from itertools import combinations, product


def assignments(strata):
    choices = tuple(combinations(s.positions, s.reference_size) for s in strata)
    for selections in product(*choices):
        yield tuple(sorted(i for group in selections for i in group))
