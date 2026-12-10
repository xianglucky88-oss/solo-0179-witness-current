from math import fsum, sqrt
from .sample import Sample
from .cohorts import cohorts
from .split import split


def standardize_pooled(bundle):
    columns = tuple(zip(*(row.vector for row in bundle.rows)))
    means = tuple(fsum(col) / len(col) for col in columns)
    scales = tuple(sqrt(fsum((v - m) ** 2 for v in col) / len(col)) or 1.0
                   for col, m in zip(columns, means))
    data = tuple(Sample(row.key, tuple((x - m) / s for x, m, s in zip(row.vector, means, scales)), row.block)
                 for row in bundle.rows)
    a, b = split(len(data), bundle.original)
    return cohorts((data[i] for i in a), (data[i] for i in b)), (means, scales)
