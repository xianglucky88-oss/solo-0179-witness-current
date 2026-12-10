from math import fsum


def within(values, group, diagonal):
    return fsum((values[i][j] for i in group for j in group if diagonal or i != j))


def across(values, a, b):
    return fsum(values[i][j] for i in a for j in b)
