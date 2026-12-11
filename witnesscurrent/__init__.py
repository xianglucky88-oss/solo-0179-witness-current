"""Embedding distribution tests with exchangeability-aware local evidence."""
from .ablation import ablate_axes
from .authorization import (
    AuthorizationManager,
    AuthorizationObservation,
    AuthorizationRegistry,
    AuthorizationService,
    AuthorizationSpec,
    AuthorizationLedger,
    FederatedAuthorizationSession,
    Interval,
    PrefixEvidenceRegistry,
    PrefixInterval,
    PrefixReport,
    StationContribution,
    SupplyStation,
    authorization_seed,
    issue_authorization,
    make_prefix_interval,
    merge_station_contributions,
    prefix_radius,
    run_authorization,
    stations_from_cohorts,
)
from .approximate import approximate_mmd
from .bandwidth import median_bandwidth
from .cohorts import cohorts
from .exemplars import exemplars
from .gaussian import RBF
from .gram import gram
from .hypothesis import permutation_test
from .linear import linear
from .localization import localize
from .mmd import mmd
from .multi_kernel import kernel_mixture
from .random_features import (
    RandomFeatures,
    StableRandomFeatures,
    random_feature_similarity,
    random_features,
    stable_random_features,
)
from .sample import Sample
from .sensitivity import bandwidth_study
from .separation import witness_identity
from .standardize import standardize_pooled
from .witness import witness
from .joint_inference import KernelView, joint_permutation_test
