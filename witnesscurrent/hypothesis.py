from dataclasses import dataclass
from .gram import gram
from .mmd import mmd
from .null_plan import plan
from .tail import tail_probability


@dataclass(frozen=True)
class TestResult:
    statistic: float
    p_value: float
    method: str
    assignment_count: int
    null: tuple[float, ...]


def permutation_test(bundle, kernel, *, method='auto', repetitions=199, seed=0, biased=False):
    null = plan(bundle, method, repetitions, seed)
    matrix = gram(bundle, kernel)
    observed = mmd(matrix, bundle.original, biased=biased)
    statistics = tuple(mmd(matrix, key, biased=biased) for key in null.labels)
    return TestResult(observed, tail_probability(observed, statistics, exact=null.method == 'exact'),
                      null.method, null.population, statistics)
