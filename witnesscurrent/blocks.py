from dataclasses import dataclass
from .split import split


@dataclass(frozen=True)
class Stratum:
    block: str
    positions: tuple[int, ...]
    reference_size: int


def strata(bundle):
    groups = {}
    for i, row in enumerate(bundle.rows):
        groups.setdefault(row.block, []).append(i)
    known, _ = split(len(bundle.rows), bundle.original)
    reference = set(known)
    return tuple(Stratum(k, tuple(v), len(reference.intersection(v))) for k, v in sorted(groups.items()))
