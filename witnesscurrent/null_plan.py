from dataclasses import dataclass
from .blocks import strata
from .cardinality import assignment_count
from .exact_null import assignments
from .sampled_null import sampled_assignments


@dataclass(frozen=True)
class NullPlan:
    method: str
    population: int
    draws: int
    labels: object


def plan(bundle, method, repetitions, seed, *, work_factor=1):
    if method not in ('auto', 'exact', 'sampled') or type(repetitions) is not int or not 1 <= repetitions <= 5000:
        raise ValueError('unsupported permutation configuration')
    block = strata(bundle)
    population = assignment_count(block)
    cap = min(5000, 20_000_000 // (work_factor * len(bundle.rows) ** 2))
    exact = method == 'exact' or (method == 'auto' and population <= min(cap, repetitions))
    if (population if exact else repetitions) > cap:
        raise ValueError(f'permutation budget exceeds {cap} assignments')
    if exact:
        return NullPlan('exact', population, population, assignments(block))
    return NullPlan('sampled', population, repetitions, sampled_assignments(block, repetitions, seed))
