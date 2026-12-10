from .sample import Sample
from .cohorts import cohorts
from .split import split


def project(bundle, axes):
    axes = tuple(axes)
    if (not axes or len(set(axes)) != len(axes)
            or any(type(i) is not int or not 0 <= i < bundle.dimension for i in axes)):
        raise ValueError('invalid projection axes')
    a, b = split(len(bundle.rows), bundle.original)
    projected = tuple(Sample(r.key, tuple(r.vector[i] for i in axes), r.block) for r in bundle.rows)
    return cohorts((projected[i] for i in a), (projected[i] for i in b))
