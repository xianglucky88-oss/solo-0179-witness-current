from math import fsum
from .split import split
from .leave_one import leave_one
from .mmd import mmd


def witness_identity(matrix, reference):
    a, b = split(len(matrix), reference)
    scores = leave_one(matrix, a)
    gap = fsum(scores[i] for i in a) / len(a) - fsum(scores[i] for i in b) / len(b)
    return gap, mmd(matrix, a)
