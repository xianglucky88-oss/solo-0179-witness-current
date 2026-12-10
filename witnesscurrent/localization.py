from .hypothesis import permutation_test
from .multiplicity import holm
from .subgroup import subgroups


def localize(bundle, kernel, *, repetitions=99, seed=0):
    tests = {label: (permutation_test(group, kernel, repetitions=repetitions, seed=seed + i)
                     if group is not None else None)
             for i, (label, group) in enumerate(subgroups(bundle))}
    adjusted = holm({k: v.p_value for k, v in tests.items() if v is not None})
    return {key: (value, adjusted.get(key)) for key, value in tests.items()}
