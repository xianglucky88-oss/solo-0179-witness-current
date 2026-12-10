def holm(probabilities):
    if any(not 0 <= p <= 1 for p in probabilities.values()):
        raise ValueError('invalid p-value')
    ordered = sorted(probabilities, key=lambda key: (probabilities[key], key))
    adjusted, running = {}, 0.0
    for rank, key in enumerate(ordered):
        running = max(running, min(1.0, (len(ordered) - rank) * probabilities[key]))
        adjusted[key] = running
    return adjusted
