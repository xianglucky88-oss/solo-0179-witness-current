from .gram import gram
from .leave_one import leave_one


def exemplars(bundle, kernel, count):
    if type(count) is not int or not 1 <= count <= len(bundle.rows):
        raise ValueError('invalid exemplar count')
    values = leave_one(gram(bundle, kernel), bundle.original)
    labels = set(bundle.original)
    item = [(row.key, 'reference' if i in labels else 'candidate', score)
            for i, (row, score) in enumerate(zip(bundle.rows, values))]
    return tuple(sorted(item, key=lambda x: (-abs(x[2]), x[0]))[:count])
