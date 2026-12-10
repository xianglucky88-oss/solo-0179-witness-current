from .gram import gram
from .mmd import mmd
from .projection import project


def ablate_axes(bundle, kernel):
    if not 2 <= bundle.dimension <= 24:
        raise ValueError('axis ablation supports 2–24 dimensions')
    baseline = mmd(gram(bundle, kernel), bundle.original)
    scores = []
    for axis in range(bundle.dimension):
        reduced = project(bundle, (i for i in range(bundle.dimension) if i != axis))
        scores.append((axis, baseline - mmd(gram(reduced, kernel), reduced.original)))
    return tuple(sorted(scores, key=lambda x: (-abs(x[1]), x[0])))
