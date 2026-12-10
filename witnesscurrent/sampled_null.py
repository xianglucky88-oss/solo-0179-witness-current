from random import Random


def sampled_assignments(strata, repetitions, seed):
    rng = Random(seed)
    for _ in range(repetitions):
        yield tuple(sorted(i for s in strata for i in rng.sample(s.positions, s.reference_size)))
