from math import comb, prod


def assignment_count(strata):
    return prod(comb(len(s.positions), s.reference_size) for s in strata)
