"""Embedding distribution tests with exchangeability-aware local evidence."""
from .ablation import ablate_axes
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
from .random_features import random_features
from .sample import Sample
from .sensitivity import bandwidth_study
from .separation import witness_identity
from .standardize import standardize_pooled
from .witness import witness
from .joint_inference import KernelView, joint_permutation_test
from .residual_federation import (CollectionKernel, Receipt, StationInput,
                                  run_batch)
from .residual_status import (ALIGNED, EVIDENCE_CONFLICT, NO_RESIDUAL_SIGNAL,
                              NOT_COLLECTED, BatchResult, GradientDelivery)
