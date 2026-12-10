from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Gram:
    values: tuple

    def __len__(self):
        return len(self.values)


def gram(bundle, kernel):
    values = [[0.0] * len(bundle.rows) for _ in bundle.rows]
    for i, a in enumerate(bundle.rows):
        for j in range(i + 1):
            v = float(kernel(a.vector, bundle.rows[j].vector))
            if not isfinite(v) or abs(v) > 1e110:
                raise ValueError('kernel returned an unsupported value')
            values[i][j] = values[j][i] = v
    return Gram(tuple(map(tuple, values)))
