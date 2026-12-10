from math import fsum
from .split import split


def leave_one(matrix, assignment):
    a, b = split(len(matrix), assignment)
    left = set(a)
    values = matrix.values
    result = []
    for i, row in enumerate(values):
        a_count, b_count = len(a) - (i in left), len(b) - (i not in left)
        a_mean = fsum(row[j] for j in a if j != i) / a_count
        b_mean = fsum(row[j] for j in b if j != i) / b_count
        result.append(a_mean - b_mean)
    return tuple(result)
