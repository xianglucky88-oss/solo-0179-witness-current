"""Joint permutation inference for multiple views of a shared sample pool."""
from dataclasses import dataclass
from fractions import Fraction
from math import sqrt

from .gram import gram
from .kernel_sums import RelabeledSums
from .null_plan import plan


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


class _ViewScores:
    """Exact standardized-score parts for one view over the shared assignments.

    A view's statistics share a positive denominator, so only their integer
    numerators are tracked. Each standardized score is the statistic centered
    at the pool mean over the pool standard deviation, which reduces to
    deviation/sqrt(spread/size) in integer parts. A zero spread means the
    statistic genuinely never changes and every score is exactly zero.
    """

    __slots__ = ('size', 'spread', 'null_deviations', 'observed_deviation')

    def __init__(self, null_numerators, observed_numerator, exact):
        pool = list(null_numerators)
        if not exact:
            # For Monte Carlo the calibrating pool includes the observation, so
            # its treatment is symmetric with every sampled label assignment.
            pool.append(observed_numerator)
        self.size = len(pool)
        total = sum(pool)
        self.null_deviations = [self.size * numerator - total for numerator in null_numerators]
        self.observed_deviation = self.size * observed_numerator - total
        self.spread = sum(deviation * deviation for deviation in self.null_deviations)
        if not exact:
            self.spread += self.observed_deviation * self.observed_deviation

    def score(self, deviation):
        """Float of a standardized score, rounded within a couple of steps."""
        if not self.spread or not deviation:
            return 0.0
        # The squared score is at most the pool size, so this never overflows.
        magnitude = sqrt(float(Fraction(deviation * deviation * self.size, self.spread)))
        return magnitude if deviation > 0 else -magnitude


def _compare_scores(a_deviation, a_spread, b_deviation, b_spread):
    """Order two standardized scores by their exact values.

    The pool factor is common to every view and cancels, so a score orders as
    deviation/sqrt(spread); a zero spread is a constant view scored as zero.
    True ties compare equal even when the floats of the scores would coincide.
    Returns 1, 0 or -1.
    """
    a_sign = (a_deviation > 0) - (a_deviation < 0) if a_spread else 0
    b_sign = (b_deviation > 0) - (b_deviation < 0) if b_spread else 0
    if a_sign != b_sign:
        return 1 if a_sign > b_sign else -1
    if not a_sign:
        return 0
    left = a_deviation * a_deviation * b_spread
    right = b_deviation * b_deviation * a_spread
    if left == right:
        return 0
    if a_sign > 0:
        return 1 if left > right else -1
    return 1 if left < right else -1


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
    exact = null.method == 'exact'
    draws = len(assignments)
    adjustment = int(not exact)
    statistics = []
    calibrated = []
    for view in views:
        accumulator = RelabeledSums(gram(bundle, view.kernel), bundle.original)
        observed_numerator, denominator = accumulator.statistic_parts(view.biased)
        numerators = []
        for assignment in assignments:
            accumulator.move(assignment)
            numerators.append(accumulator.statistic_parts(view.biased)[0])
        scores = _ViewScores(numerators, observed_numerator, exact)
        statistics.append(observed_numerator / denominator)
        calibrated.append(scores)
    leaders = []
    maxima = []
    for index in range(draws):
        lead = 0
        for position in range(1, len(views)):
            if _compare_scores(calibrated[position].null_deviations[index], calibrated[position].spread,
                               calibrated[lead].null_deviations[index], calibrated[lead].spread) > 0:
                lead = position
        leader = calibrated[lead]
        leaders.append((leader.null_deviations[index], leader.spread))
        maxima.append(leader.score(leader.null_deviations[index]))
    findings = []
    for view, statistic, scores in zip(views, statistics, calibrated):
        unadjusted = (sum(deviation >= scores.observed_deviation for deviation in scores.null_deviations)
                      + adjustment) / (draws + adjustment)
        adjusted = (sum(_compare_scores(lead_deviation, lead_spread,
                                        scores.observed_deviation, scores.spread) >= 0
                        for lead_deviation, lead_spread in leaders)
                    + adjustment) / (draws + adjustment)
        findings.append(JointFinding(view.key, statistic, scores.score(scores.observed_deviation),
                                     unadjusted, adjusted))
    return JointTest(tuple(findings), null.method, null.population, null.draws, tuple(maxima))
