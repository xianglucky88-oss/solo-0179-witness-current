from .cohorts import cohorts
from .blocks import strata


def subgroups(bundle):
    reference = set(bundle.original)
    for block in strata(bundle):
        a = tuple(bundle.rows[i] for i in block.positions if i in reference)
        b = tuple(bundle.rows[i] for i in block.positions if i not in reference)
        yield block.block, cohorts(a, b) if min(len(a), len(b)) >= 2 else None
