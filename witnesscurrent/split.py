def split(size, reference):
    reference = tuple(reference)
    if (any(type(i) is not int or not 0 <= i < size for i in reference)
            or len(set(reference)) != len(reference)
            or min(len(reference), size - len(reference)) < 2):
        raise ValueError('invalid reference assignment')
    other = set(reference)
    return tuple(sorted(reference)), tuple(i for i in range(size) if i not in other)
