"""Exact group totals for floating-point Gram values under relabeling."""


class RelabeledSums:
    """Maintain exact dyadic sums; evaluate dense relabels by rebuilding."""

    def __init__(self, matrix, reference):
        ratios = [tuple(value.as_integer_ratio() for value in row[:i + 1])
                  for i, row in enumerate(matrix.values)]
        self._scale = max(divisor for row in ratios for _, divisor in row)
        self._values = [[0] * len(ratios) for _ in ratios]
        for i, row in enumerate(ratios):
            for j, (numerator, divisor) in enumerate(row):
                value = numerator * (self._scale // divisor)
                self._values[i][j] = self._values[j][i] = value
        self._size = len(ratios)
        self._n = len(reference)
        self._m = self._size - self._n
        self._set_labels(reference)

    def _set_labels(self, reference):
        self._side = [1] * self._size
        for i in reference:
            self._side[i] = 0
        self._pairs = [0, 0, 0]
        self._diagonal = [0, 0]
        for i, row in enumerate(self._values):
            side = self._side[i]
            self._diagonal[side] += row[i]
            for j in range(i):
                self._pairs[side + self._side[j]] += row[j]
        self._reference = frozenset(reference)

    def _flip(self, i):
        previous = self._side[i]
        current = 1 - previous
        row = self._values[i]
        by_side = [0, 0]
        for j, side in enumerate(self._side):
            if i != j:
                by_side[side] += row[j]
        for side, weight in enumerate(by_side):
            self._pairs[previous + side] -= weight
            self._pairs[current + side] += weight
        self._diagonal[previous] -= row[i]
        self._diagonal[current] += row[i]
        self._side[i] = current

    def move(self, reference):
        reference = frozenset(reference)
        changes = reference ^ self._reference
        # Each flip touches n-1 pairs. Rebuilding is cheaper once half the
        # positions move, including steps between distant sampled draws.
        if 2 * len(changes) >= self._size:
            self._set_labels(reference)
        else:
            for pos in changes:
                self._flip(pos)
            self._reference = reference

    def statistic_parts(self, biased):
        """Exact statistic as a numerator over a positive common denominator."""
        a, cross, b = self._pairs
        aa, bb = 2 * a, 2 * b
        n, m = self._n, self._m
        denominator_a = n * (n if biased else n - 1)
        denominator_b = m * (m if biased else m - 1)
        denominator_cross = n * m
        if biased:
            aa += self._diagonal[0]
            bb += self._diagonal[1]
        # Centering at the integer level avoids cancellation when a nearly
        # constant kernel yields a very small unbiased statistic.
        numerator = (aa * denominator_b * denominator_cross
                     + bb * denominator_a * denominator_cross
                     - 2 * cross * denominator_a * denominator_b)
        return numerator, denominator_a * denominator_b * denominator_cross * self._scale

    def statistic(self, biased):
        numerator, denominator = self.statistic_parts(biased)
        return numerator / denominator
