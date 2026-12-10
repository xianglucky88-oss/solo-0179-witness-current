"""Joint permutation inference for multiple views of a shared sample pool."""
from dataclasses import dataclass
from math import fsum, sqrt

from .gram import gram
from .kernel_sums import RelabeledSums
from .null_plan import plan
from .tail import tail_probability


@dataclass(frozen=True)
class KernelView:
    key: str
    kernel: object
    biased: bool = False

    def __post_init__(self):
        if not isinstance(self.key, str) or not self.key or not callable(self.kernel) or type(self.biased) is not bool:
            raise ValueError('a kernel view needs a nonempty key, kernel and Boolean bias flag')


@dataclass(frozen=True)
class JointFinding:
    key: str
    statistic: float
    standardized: float
    unadjusted: float
    adjusted: float


@dataclass(frozen=True)
class JointTest:
    findings: tuple[JointFinding, ...]
    method: str
    assignment_count: int
    draws: int
    max_null: tuple[float, ...]


def _standardize(observed, null, exact):
    # For Monte Carlo the calibrating pool includes the observation, so its
    # treatment is symmetric with every sampled label assignment.
    pool = null if exact else (*null, observed)
    low, high = min(pool), max(pool)
    width = high - low
    if not width:
        return 0.0, (0.0,) * len(null)
    coordinates = tuple((x - low) / width for x in pool)
    size = len(coordinates)
    center = fsum(coordinates) / size
    spread = sqrt(fsum((x - center) ** 2 for x in coordinates) / size)
    z = ((observed - low) / width - center) / spread
    return z, tuple((x - center) / spread for x in coordinates[:len(null)])


def joint_permutation_test(bundle, views, *, method='auto', repetitions=199, seed=0):
    """Single-step max-statistic correction for prespecified kernel views.

    Every view uses the same block-preserving assignment. Calibration handles
    different kernel scales and constant views. This is a joint global-null
    procedure; strong control over arbitrary partial nulls requires further
    assumptions about the family of statistics.
    """
    views = tuple(views)
    if not 1 <= len(views) <= 12 or len({view.key for view in views}) != len(views):
        raise ValueError('expected one to twelve views with unique keys')
    null = plan(bundle, method, repetitions, seed, work_factor=len(views))
    assignments = tuple(null.labels)
    null_maxima = [float('-inf')] * len(assignments)
    exact = null.method == 'exact'
    prepared = []
    for view in views:
        accumulator = RelabeledSums(gram(bundle, view.kernel), bundle.original)
        observed = accumulator.statistic(view.biased)
        distribution = []
        for assignment in assignments:
            accumulator.move(assignment)
            distribution.append(accumulator.statistic(view.biased))
        z, standardized = _standardize(observed, tuple(distribution), exact)
        for index, value in enumerate(standardized):
            null_maxima[index] = max(null_maxima[index], value)
        tolerance = 1e-12 * max(abs(z), 1.0)
        raw = tail_probability(z, standardized, exact=exact, tolerance=tolerance)
        prepared.append((view.key, observed, z, raw, tolerance))
    maxima = tuple(null_maxima)
    findings = tuple(JointFinding(key, estimate, z, raw, tail_probability(z, maxima, exact=exact, tolerance=tolerance))
                     for key, estimate, z, raw, tolerance in prepared)
    return JointTest(findings, null.method, null.population, null.draws, maxima)
