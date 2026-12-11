"""Prefix-confirmed authorization evidence for distributed Gaussian RF MMD.

The two embedding groups stay in their own :class:`SupplyStation`.  An
authorization id determines one independent stable random-feature map.  Each
authorization produces a bounded, unbiased estimate of the existing biased
Gaussian two-sample statistic.

Confirmation is prefix based: id ``k`` is confirmed only when ids ``1..k``
have all arrived.  A :class:`PrefixEvidenceRegistry` keeps the prefix means,
conservative simultaneous Hoeffding intervals, and their running intersection.
The error budgets for prefix ``k`` are ``alpha / (k*(k+1))``; their sum is
``alpha``, giving simultaneous coverage of every reported prefix interval with
probability at least the caller-selected confidence.  At 95% confidence and
``k=65536`` the deterministic interval width is below ``1/8``.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import fsum, isfinite, log, sqrt
from typing import Optional

from .gaussian import RBF
from .random_features import StableRandomFeatures, stable_random_features
from .sample import Sample

ESTIMATE_MIN = 0.0
ESTIMATE_MAX = 4.0

DEFAULT_CONFIDENCE = 0.95
DEFAULT_TARGET_WIDTH = 1.0 / 8.0
GUARANTEED_PREFIX = 65_536
GUARANTEED_WIDTH = 1.0 / 8.0

STATUS_PENDING = "pending"
STATUS_QUALIFIED = "qualified"
STATUS_CONFLICTED = "conflicted"

_WIDTH_EPSILON = 1e-12
_MASK64 = (1 << 64) - 1


def _positive_integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _confidence(value: float) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("confidence must be a number in (0, 1)") from exc
    if not isfinite(result) or not 0.0 < result < 1.0:
        raise ValueError("confidence must lie strictly between 0 and 1")
    return result


def _target_width(value: Optional[float]) -> Optional[float]:
    if value is None:
        return None
    result = float(value)
    if not isfinite(result) or result <= 0.0:
        raise ValueError("target_width must be a positive finite number")
    return result


def _splitmix64(value: int) -> int:
    """Deterministic 64-bit mixer used to derive independent auth streams."""
    value = (value + 0x9E3779B97F4A7C15) & _MASK64
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & _MASK64
    return value ^ (value >> 31)


def authorization_seed(master_seed: int, authorization_id: int) -> int:
    """Return a stable per-authorization seed independent of packet order."""
    if isinstance(master_seed, bool) or not isinstance(master_seed, int):
        raise ValueError("master_seed must be an integer")
    authorization_id = _positive_integer(authorization_id, "authorization_id")
    mixed = (int(master_seed) & _MASK64) ^ (
        (authorization_id * 0x9E3779B97F4A7C15) & _MASK64
    )
    return _splitmix64(mixed)


def clamp_estimate(value: float) -> float:
    """Enforce the contractual [0, 4] range and remove round-off excursions."""
    result = float(value)
    if not isfinite(result):
        raise ValueError("authorization estimate must be finite")
    if result < ESTIMATE_MIN:
        if result < -1e-10:
            raise ValueError("authorization estimate is below zero")
        result = ESTIMATE_MIN
    elif result > ESTIMATE_MAX:
        if result > ESTIMATE_MAX + 1e-10:
            raise ValueError("authorization estimate exceeds four")
        result = ESTIMATE_MAX
    return result


@dataclass(frozen=True)
class Interval:
    """A closed real interval."""

    lower: float
    upper: float

    def __post_init__(self) -> None:
        lower, upper = float(self.lower), float(self.upper)
        if not isfinite(lower) or not isfinite(upper) or lower > upper:
            raise ValueError("interval must be nonempty and have finite endpoints")
        object.__setattr__(self, "lower", lower)
        object.__setattr__(self, "upper", upper)

    @property
    def width(self) -> float:
        return self.upper - self.lower

    def contains(self, value: float) -> bool:
        return self.lower <= float(value) <= self.upper

    def intersection(self, other: "Interval") -> Optional["Interval"]:
        lower = max(self.lower, other.lower)
        upper = min(self.upper, other.upper)
        if lower > upper:
            return None
        return Interval(lower, upper)


def prefix_radius(prefix: int, confidence: float = DEFAULT_CONFIDENCE) -> float:
    """Conservative Hoeffding half-width for a prefix mean of [0, 4] values.

    The per-prefix failure budget is ``alpha/(k(k+1))``.  Since
    ``sum_{k>=1} 1/(k(k+1)) = 1``, the union bound covers every prefix.
    """
    k = _positive_integer(prefix, "prefix")
    alpha = 1.0 - _confidence(confidence)
    budget = alpha / (k * (k + 1))
    return sqrt(8.0 * log(2.0 / budget) / k)


def make_prefix_interval(
    mean: float,
    prefix: int,
    confidence: float = DEFAULT_CONFIDENCE,
    *,
    clip_to_support: bool = True,
) -> Interval:
    mean = float(mean)
    if not isfinite(mean) or not ESTIMATE_MIN <= mean <= ESTIMATE_MAX:
        raise ValueError("prefix mean must lie in [0, 4]")
    radius = prefix_radius(prefix, confidence)
    lower = mean - radius
    upper = mean + radius
    if clip_to_support:
        lower = max(ESTIMATE_MIN, lower)
        upper = min(ESTIMATE_MAX, upper)
    return Interval(lower, upper)


@dataclass(frozen=True)
class AuthorizationSpec:
    """Immutable random-feature authorization for one id."""

    authorization_id: int
    seed: int
    bandwidth: float = 1.0
    feature_count: int = 1
    master_seed: Optional[int] = None

    def __post_init__(self) -> None:
        _positive_integer(self.authorization_id, "authorization_id")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValueError("seed must be an integer")
        RBF(self.bandwidth)
        if not 1 <= self.feature_count <= 2048:
            raise ValueError("feature_count must be between 1 and 2048")

    def features(self, dimension: int) -> StableRandomFeatures:
        return stable_random_features(
            dimension, self.feature_count, self.bandwidth, self.seed
        )


def issue_authorization(
    master_seed: int,
    authorization_id: int,
    bandwidth: float = 1.0,
    feature_count: int = 1,
) -> AuthorizationSpec:
    """Issue a deterministic, independently seeded authorization."""
    authorization_id = _positive_integer(authorization_id, "authorization_id")
    RBF(bandwidth)
    if not 1 <= feature_count <= 2048:
        raise ValueError("feature_count must be between 1 and 2048")
    return AuthorizationSpec(
        authorization_id=authorization_id,
        seed=authorization_seed(master_seed, authorization_id),
        bandwidth=float(bandwidth),
        feature_count=feature_count,
        master_seed=master_seed,
    )


@dataclass(frozen=True)
class StationContribution:
    """Local sufficient feature means returned by one supply station."""

    station: str
    authorization_id: int
    mean_features: tuple[float, ...]
    row_count: int

    def __post_init__(self) -> None:
        if not isinstance(self.station, str) or not self.station:
            raise ValueError("station name must be a nonempty string")
        _positive_integer(self.authorization_id, "authorization_id")
        means = tuple(float(value) for value in self.mean_features)
        if not means or any(not isfinite(value) for value in means):
            raise ValueError("station contribution must contain finite feature means")
        if not isinstance(self.row_count, int) or self.row_count < 2:
            raise ValueError("station contribution has an invalid row count")
        object.__setattr__(self, "mean_features", means)


@dataclass(frozen=True)
class AuthorizationObservation:
    """Scalar authorization estimate delivered to the prefix ledger."""

    authorization_id: int
    estimate: float
    seed: Optional[int] = None

    def __post_init__(self) -> None:
        _positive_integer(self.authorization_id, "authorization_id")
        object.__setattr__(self, "estimate", clamp_estimate(self.estimate))


class SupplyStation:
    """A data-supply station that retains one embedding group locally."""

    def __init__(self, name: str, rows: tuple[Sample, ...] | list[Sample]):
        if not isinstance(name, str) or not name:
            raise ValueError("station name must be a nonempty string")
        rows = tuple(rows)
        if not 2 <= len(rows) <= 512:
            raise ValueError("each supply station must hold 2–512 samples")
        if any(not isinstance(row, Sample) for row in rows):
            raise ValueError("station rows must be Sample instances")
        dimensions = {len(row.vector) for row in rows}
        if len(dimensions) != 1:
            raise ValueError("all rows at a station must have the same dimension")
        keys = [row.key for row in rows]
        if len(set(keys)) != len(keys):
            raise ValueError("station row keys must be unique")
        self.name = name
        # Canonical key order makes summation and derived streams independent
        # of the order in which rows or response packets are presented.
        self.rows: tuple[Sample, ...] = tuple(sorted(rows, key=lambda row: row.key))
        self.dimension = dimensions.pop()

    def mean_features(self, features: StableRandomFeatures) -> tuple[float, ...]:
        if features.dimension != self.dimension:
            raise ValueError("feature map dimension differs from station embeddings")
        transformed = [features.transform(row.vector) for row in self.rows]
        return tuple(fsum(column) / len(self.rows) for column in zip(*transformed))

    def contribution(self, spec: AuthorizationSpec) -> StationContribution:
        features = spec.features(self.dimension)
        return StationContribution(
            station=self.name,
            authorization_id=spec.authorization_id,
            mean_features=self.mean_features(features),
            row_count=len(self.rows),
        )


def stations_from_cohorts(bundle, *, name_a: str = "reference-station", name_b: str = "candidate-station"):
    """Split an existing :class:`~witnesscurrent.cohorts.Cohorts` into stations."""
    group_size = len(bundle.original)
    return (
        SupplyStation(name_a, bundle.rows[:group_size]),
        SupplyStation(name_b, bundle.rows[group_size:]),
    )


def merge_station_contributions(
    left: StationContribution, right: StationContribution
) -> float:
    """Merge only feature means and return the bounded biased RF statistic."""
    if left.authorization_id != right.authorization_id:
        raise ValueError("station contributions belong to different authorizations")
    if len(left.mean_features) != len(right.mean_features):
        raise ValueError("station feature widths differ")
    estimate = fsum(
        (x - y) ** 2 for x, y in zip(left.mean_features, right.mean_features)
    )
    return clamp_estimate(estimate)


def run_authorization(
    station_a: SupplyStation,
    station_b: SupplyStation,
    authorization_id: int,
    master_seed: int = 19,
    bandwidth: float = 1.0,
    feature_count: int = 1,
) -> AuthorizationObservation:
    """Run one complete independent authorization at the two stations."""
    if station_a.dimension != station_b.dimension:
        raise ValueError("the two embedding groups must share a dimension")
    spec = issue_authorization(master_seed, authorization_id, bandwidth, feature_count)
    contribution_a = station_a.contribution(spec)
    contribution_b = station_b.contribution(spec)
    return AuthorizationObservation(
        authorization_id,
        merge_station_contributions(contribution_a, contribution_b),
        seed=spec.seed,
    )


class AuthorizationService:
    """Convenience orchestration for two local supply stations."""

    def __init__(
        self,
        station_a: SupplyStation,
        station_b: SupplyStation,
        master_seed: int = 19,
        bandwidth: float = 1.0,
        feature_count: int = 1,
    ):
        if station_a.dimension != station_b.dimension:
            raise ValueError("the two embedding groups must share a dimension")
        self.station_a = station_a
        self.station_b = station_b
        self.master_seed = master_seed
        self.bandwidth = bandwidth
        self.feature_count = feature_count

    def spec(self, authorization_id: int) -> AuthorizationSpec:
        return issue_authorization(
            self.master_seed,
            authorization_id,
            self.bandwidth,
            self.feature_count,
        )

    def sample(self, authorization_id: int) -> AuthorizationObservation:
        spec = self.spec(authorization_id)
        return AuthorizationObservation(
            spec.authorization_id,
            merge_station_contributions(
                self.station_a.contribution(spec),
                self.station_b.contribution(spec),
            ),
            seed=spec.seed,
        )


@dataclass(frozen=True)
class PrefixReport:
    """Public state for one confirmed prefix."""

    prefix: int
    sample_count: int
    average_estimate: float
    interval: Interval
    common_range: Optional[Interval]
    status: str
    confidence: float
    target_width: Optional[float]
    conflict_id: Optional[int] = None
    conflict_interval: Optional[Interval] = None
    previous_common_range: Optional[Interval] = None

    @property
    def mean(self) -> float:
        return self.average_estimate

    @property
    def current_interval(self) -> Interval:
        return self.interval

    @property
    def common_interval(self) -> Optional[Interval]:
        return self.common_range

    @property
    def common_width(self) -> Optional[float]:
        return None if self.common_range is None else self.common_range.width

    @property
    def is_pending(self) -> bool:
        return self.status == STATUS_PENDING

    @property
    def is_qualified(self) -> bool:
        return self.status == STATUS_QUALIFIED

    @property
    def is_conflicted(self) -> bool:
        return self.status == STATUS_CONFLICTED

    @property
    def state_label(self) -> str:
        """Chinese business-facing state label."""
        return {
            STATUS_PENDING: "待定",
            STATUS_QUALIFIED: "达标",
            STATUS_CONFLICTED: "冲突",
        }[self.status]

    @property
    def state(self) -> str:
        return self.status

    @property
    def first_conflict_id(self) -> Optional[int]:
        return self.conflict_id

    @property
    def common_lower(self) -> Optional[float]:
        return None if self.common_range is None else self.common_range.lower

    @property
    def common_upper(self) -> Optional[float]:
        return None if self.common_range is None else self.common_range.upper


class _KahanSum:
    __slots__ = ("total", "compensation")

    def __init__(self) -> None:
        self.total = 0.0
        self.compensation = 0.0

    def add(self, value: float) -> None:
        adjusted = value - self.compensation
        updated = self.total + adjusted
        self.compensation = (updated - self.total) - adjusted
        self.total = updated


class PrefixEvidenceRegistry:
    """Out-of-order/retransmission-safe prefix confirmation and intervals."""

    def __init__(
        self,
        confidence: float = DEFAULT_CONFIDENCE,
        target_width: Optional[float] = DEFAULT_TARGET_WIDTH,
        *,
        confidence_level: Optional[float] = None,
        required_width: Optional[float] = None,
        clip_intervals: bool = True,
    ):
        if confidence_level is not None:
            confidence = confidence_level
        if required_width is not None:
            target_width = required_width
        self.confidence = _confidence(confidence)
        self.target_width = _target_width(target_width)
        self.clip_intervals = clip_intervals
        self._records: dict[int, float] = {}
        self._reports: dict[int, PrefixReport] = {}
        self._intervals: dict[int, Interval] = {}
        self._common_ranges: dict[int, Optional[Interval]] = {}
        self._confirmed_prefix = 0
        self._sum = _KahanSum()
        self._conflict_id: Optional[int] = None
        self._conflict_interval: Optional[Interval] = None
        self._previous_common_range: Optional[Interval] = None

    @property
    def confirmed_prefix(self) -> int:
        return self._confirmed_prefix

    @property
    def received_ids(self) -> tuple[int, ...]:
        return tuple(sorted(self._records))

    @property
    def received_count(self) -> int:
        return len(self._records)

    @property
    def conflict_id(self) -> Optional[int]:
        return self._conflict_id

    @property
    def conflict_evidence(self) -> Optional[PrefixReport]:
        return self._reports.get(self._conflict_id) if self._conflict_id else None

    @property
    def state(self) -> str:
        report = self.current_report()
        return STATUS_PENDING if report is None else report.status

    def get_prefix(self, prefix: int) -> Optional[PrefixReport]:
        return self.report(prefix)

    def report(self, prefix: int) -> Optional[PrefixReport]:
        return self._reports[_positive_integer(prefix, "prefix")]

    prefix_report = report

    def reports(self) -> tuple[PrefixReport, ...]:
        return tuple(self._reports[k] for k in sorted(self._reports))

    def current_report(self) -> Optional[PrefixReport]:
        return self._reports.get(self._confirmed_prefix)

    # Concise aliases used by callers who prefer ledger terminology.
    latest = current_report
    snapshot = current_report

    def receive(
        self,
        authorization_id: int | AuthorizationObservation | dict,
        estimate: Optional[float] = None,
    ) -> Optional[PrefixReport]:
        """Store one authorization result and advance contiguous confirmation.

        Accepts either ``receive(id, estimate)`` or an
        :class:`AuthorizationObservation`/mapping with ``authorization_id`` and
        ``estimate``.  Duplicate ids are retransmissions and never change
        confirmation count.  Future ids are buffered until every id from one
        through the next prefix is present.
        """
        if estimate is None:
            if isinstance(authorization_id, AuthorizationObservation):
                estimate = authorization_id.estimate
                authorization_id = authorization_id.authorization_id
            elif isinstance(authorization_id, dict):
                estimate = authorization_id["estimate"]
                authorization_id = authorization_id["authorization_id"]
            elif hasattr(authorization_id, "authorization_id") and hasattr(
                authorization_id, "estimate"
            ):
                estimate = authorization_id.estimate
                authorization_id = authorization_id.authorization_id
            else:
                raise TypeError("receive requires (authorization_id, estimate) or an observation")

        authorization_id = _positive_integer(authorization_id, "authorization_id")

        # Retransmissions are idempotent: the first accepted payload defines
        # the authorization and a repeated id never alters confirmation state.
        if authorization_id in self._records:
            return self.current_report()

        estimate = clamp_estimate(estimate)

        self._records[authorization_id] = estimate
        while self._confirmed_prefix + 1 in self._records:
            self._confirmed_prefix += 1
            self._advance_prefix(self._confirmed_prefix)
        return self.current_report()

    add = receive
    submit = receive
    record = receive
    receive_result = receive
    add_authorization = receive

    def _advance_prefix(self, prefix: int) -> None:
        self._sum.add(self._records[prefix])
        mean = self._sum.total / prefix
        interval = make_prefix_interval(
            mean,
            prefix,
            self.confidence,
            clip_to_support=self.clip_intervals,
        )
        self._intervals[prefix] = interval

        if prefix == 1:
            common_range: Optional[Interval] = interval
        else:
            previous = self._common_ranges[prefix - 1]
            common_range = None if previous is None else previous.intersection(interval)
        self._common_ranges[prefix] = common_range

        if self._conflict_id is None and common_range is None:
            self._conflict_id = prefix
            self._conflict_interval = interval
            self._previous_common_range = self._common_ranges[prefix - 1]

        if self._conflict_id is not None:
            status = STATUS_CONFLICTED
        elif common_range is None:  # defensive; conflict is always recorded above
            status = STATUS_CONFLICTED
        elif (
            self.target_width is not None
            and common_range.width <= self.target_width + _WIDTH_EPSILON
        ):
            status = STATUS_QUALIFIED
        else:
            status = STATUS_PENDING

        report = PrefixReport(
            prefix=prefix,
            sample_count=prefix,
            average_estimate=mean,
            interval=interval,
            common_range=common_range,
            status=status,
            confidence=self.confidence,
            target_width=self.target_width,
            conflict_id=self._conflict_id,
            conflict_interval=self._conflict_interval,
            previous_common_range=self._previous_common_range,
        )
        self._reports[prefix] = report

    def stop(self) -> Optional[PrefixReport]:
        """Return the latest confirmed state; inspection never mutates evidence."""
        return self.current_report()


# Descriptive aliases for alternative caller-facing names.
AuthorizationLedger = PrefixEvidenceRegistry
AuthorizationRegistry = PrefixEvidenceRegistry
AuthorizationManager = PrefixEvidenceRegistry
EvidenceRegistry = PrefixEvidenceRegistry
AuthorizationTracker = PrefixEvidenceRegistry
PrefixEvidence = PrefixEvidenceRegistry
PrefixInterval = Interval
Station = SupplyStation
CommonRange = Interval
BatchAuthorizationService = AuthorizationService


@dataclass(frozen=True)
class FederatedAuthorizationSession:
    """Tie two stations, independent auth sampling, and the prefix ledger."""

    station_a: SupplyStation
    station_b: SupplyStation
    master_seed: int = 19
    bandwidth: float = 1.0
    feature_count: int = 1
    confidence: float = DEFAULT_CONFIDENCE
    target_width: Optional[float] = DEFAULT_TARGET_WIDTH

    def __post_init__(self) -> None:
        if self.station_a.dimension != self.station_b.dimension:
            raise ValueError("the two embedding groups must share a dimension")
        _confidence(self.confidence)
        _target_width(self.target_width)

    def service(self) -> AuthorizationService:
        return AuthorizationService(
            self.station_a,
            self.station_b,
            master_seed=self.master_seed,
            bandwidth=self.bandwidth,
            feature_count=self.feature_count,
        )

    def ledger(self) -> PrefixEvidenceRegistry:
        return PrefixEvidenceRegistry(self.confidence, self.target_width)

    def authorize(self, authorization_id: int, ledger: PrefixEvidenceRegistry) -> Optional[PrefixReport]:
        observation = self.service().sample(authorization_id)
        return ledger.receive(observation.authorization_id, observation.estimate)

    def run(
        self,
        authorization_ids: tuple[int, ...] | list[int] | range,
        *,
        ledger: Optional[PrefixEvidenceRegistry] = None,
        response_order: Optional[tuple[int, ...] | list[int]] = None,
    ) -> PrefixEvidenceRegistry:
        """Sample and deliver ids, optionally in a different response order."""
        ledger = ledger or self.ledger()
        ids = tuple(authorization_ids)
        if response_order is None:
            order = ids
        else:
            order = tuple(response_order)
            if sorted(order) != sorted(ids):
                raise ValueError("response_order must contain exactly the authorization ids")
        service = self.service()
        observations = {aid: service.sample(aid) for aid in ids}
        for aid in order:
            observation = observations[aid]
            ledger.receive(observation.authorization_id, observation.estimate)
        return ledger
