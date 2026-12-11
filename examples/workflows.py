"""Deterministic demonstrations through the public APIs."""
from contextlib import contextmanager
from math import isclose
from witnesscurrent import (RBF, Sample, ablate_axes, approximate_mmd, bandwidth_study,
                            cohorts, exemplars, gram, kernel_mixture, linear, localize,
                            median_bandwidth, mmd, permutation_test, random_features,
                            standardize_pooled, witness, witness_identity)


def fixture():
    return cohorts(
        [Sample('a', (0, 0), 'east'), Sample('b', (0, 1), 'east'),
         Sample('c', (1, 0), 'west'), Sample('d', (1, 1), 'west')],
        [Sample('e', (3, 0), 'east'), Sample('f', (3, 1), 'east'),
         Sample('g', (1, 0), 'west'), Sample('h', (1, 1), 'west')],
    )


@contextmanager
def rejected():
    """Verify that a demo's invalid input raises ValueError."""
    try:
        yield
    except ValueError:
        return
    raise AssertionError('expected ValueError')


def demo_statistic():
    bundle = fixture()
    matrix = gram(bundle, linear)
    assert isclose(mmd(matrix, bundle.original, biased=True), 2.25)
    same = cohorts([Sample('a', (0,)), Sample('b', (1,))],
                   [Sample('c', (0,)), Sample('d', (1,))])
    assert mmd(gram(same, linear), same.original) < 0
    with rejected():
        mmd(matrix, (0, 0, 2))


def demo_exact():
    bundle = fixture()
    result = permutation_test(bundle, RBF(1), method='exact')
    assert result.method == 'exact' and result.assignment_count == len(result.null) == 36
    assert 0 < result.p_value <= 1
    large = cohorts([Sample(f'a{i}', (i,)) for i in range(8)],
                    [Sample(f'b{i}', (i,)) for i in range(8)])
    with rejected():
        permutation_test(large, linear, method='exact')


def demo_sampled():
    bundle = fixture()
    a = permutation_test(bundle, RBF(1), method='sampled', repetitions=17, seed=43)
    b = permutation_test(bundle, RBF(1), method='sampled', repetitions=17, seed=43)
    assert a == b and len(a.null) == 17 and 1 / 18 <= a.p_value <= 1
    with rejected():
        permutation_test(bundle, RBF(1), repetitions=5001)


def demo_witness():
    bundle = fixture()
    point = witness(bundle, linear, (2, 1))
    assert point.value == point.reference_mean - point.candidate_mean == -3
    result = witness_identity(gram(bundle, linear), bundle.original)
    assert isclose(result[0], result[1])
    with rejected():
        witness(bundle, linear, (1,))


def demo_exemplars():
    bundle = fixture()
    evidence = exemplars(bundle, RBF(1), 2)
    assert len({row[0] for row in evidence}) == 2
    assert abs(evidence[0][2]) >= abs(evidence[1][2])
    with rejected():
        exemplars(bundle, RBF(1), 0)


def demo_localize():
    from witnesscurrent.multiplicity import holm
    original = fixture()
    bundle = cohorts(original.rows[:4] + (Sample('new', (1, 0), 'rare'),), original.rows[4:])
    report = localize(bundle, RBF(1), repetitions=36)
    assert report['rare'] == (None, None)
    assert report['east'][0].p_value <= report['east'][1]
    with rejected():
        holm({'east': -1})


def demo_ablate():
    bundle = fixture()
    assert ablate_axes(bundle, linear)[0][0] == 0
    flat = cohorts([Sample('a', (0,)), Sample('b', (1,))],
                   [Sample('c', (0,)), Sample('d', (1,))])
    with rejected():
        ablate_axes(flat, linear)


def demo_standardize():
    bundle = fixture()
    scaled, (means, scales) = standardize_pooled(bundle)
    assert means == (1.25, 0.5) and all(s > 0 for s in scales)
    assert tuple(r.block for r in scaled.rows) == tuple(r.block for r in bundle.rows)
    assert all(isclose(sum(axis), 0, abs_tol=1e-12) for axis in zip(*(r.vector for r in scaled.rows)))
    with rejected():
        cohorts(bundle.rows[:4], bundle.rows[:4])


def demo_sensitivity():
    bundle = fixture()
    base = median_bandwidth(bundle)
    report = bandwidth_study(bundle, (0.5, 1, 2), repetitions=36)
    assert [x[0] for x in report] == [base / 2, base, base * 2]
    assert {len(result.null) for _, result in report} == {36}
    kernel = kernel_mixture((RBF(1), RBF(2)), (1, 3))
    assert kernel((1, 1), (1, 1)) == 1
    with rejected():
        kernel_mixture((RBF(1), RBF(2)), (0, 0))


def demo_approximate():
    bundle = fixture()
    features = random_features(bundle.dimension, 1024, 1, 19)
    estimate = approximate_mmd(bundle, features)
    assert estimate == approximate_mmd(bundle, random_features(2, 1024, 1, 19))
    assert abs(estimate - mmd(gram(bundle, RBF(1)), bundle.original, biased=True)) < 0.06
    with rejected():
        approximate_mmd(bundle, random_features(1, 10, 1, 19))


def demo_joint_inference():
    from witnesscurrent import KernelView, RBF, Sample, cohorts, joint_permutation_test

    rows = [Sample(str(i), (value,), str(i % 2)) for i, value in enumerate((0, 1, 0, 2, 3, 5, 6, 7))]
    bundle = cohorts(rows[:4], rows[4:])
    views = (KernelView('near', RBF(0.8)), KernelView('wide', RBF(3.0), True),
             KernelView('constant', lambda left, right: 1.0))
    result = joint_permutation_test(bundle, views, method='exact')
    assert result.draws == 36 and len(result.max_null) == 36
    assert all(row.adjusted >= row.unadjusted for row in result.findings)
    assert result.findings[-1].statistic == 0 and result.findings[-1].adjusted == 1
    with rejected():
        joint_permutation_test(bundle, (views[0], views[0]))


def demo_authorization():
    from witnesscurrent import (
        AuthorizationService,
        PrefixEvidenceRegistry,
        RBF,
        Sample,
        SupplyStation,
        gram,
        mmd,
        stable_random_features,
    )

    bundle = fixture()
    exact = mmd(gram(bundle, RBF(1)), bundle.original, biased=True)

    feature_map = stable_random_features(bundle.dimension, 32, 1.0, 20261211)
    assert abs(feature_map.similarity(bundle.rows[0].vector, bundle.rows[0].vector) - 1.0) <= 1e-9

    shift = (1000.0, -500.0)
    moved_rows = [
        Sample(row.key, tuple(value + delta for value, delta in zip(row.vector, shift)), row.block)
        for row in bundle.rows
    ]
    moved_map = stable_random_features(bundle.dimension, 32, 1.0, 20261211)
    for i in range(len(bundle.rows)):
        for j in range(i + 1, len(bundle.rows)):
            before = feature_map.similarity(bundle.rows[i].vector, bundle.rows[j].vector)
            after = moved_map.similarity(moved_rows[i].vector, moved_rows[j].vector)
            assert abs(before - after) <= 1e-9

    station_a = SupplyStation('authorization-east', list(bundle.rows[:4]))
    station_b = SupplyStation('authorization-west', list(bundle.rows[4:]))
    service = AuthorizationService(
        station_a, station_b, master_seed=20261211, bandwidth=1.0, feature_count=1
    )
    ledger = PrefixEvidenceRegistry(confidence=0.95, target_width=1.0 / 8.0)
    for authorization_id in range(1, 65_537):
        observation = service.sample(authorization_id)
        assert 0.0 <= observation.estimate <= 4.0
        ledger.receive(observation.authorization_id, observation.estimate)

    final = ledger.report(65_536)
    assert ledger.conflict_id is None
    assert final.is_qualified
    assert final.common_range is not None
    assert final.common_width <= 1.0 / 8.0
    assert abs(final.average_estimate - exact) < 0.03

    conflict_ledger = PrefixEvidenceRegistry(confidence=0.95, target_width=1.0 / 8.0)
    conflict_sequence = [0.0] * 4 + [4.0] * 1311
    for authorization_id, estimate in enumerate(conflict_sequence, start=1):
        conflict_ledger.receive(authorization_id, estimate)
    conflict = conflict_ledger.report(1315)
    assert conflict_ledger.conflict_id == 1315
    assert conflict.is_conflicted
    assert conflict.conflict_interval is not None
    assert conflict.previous_common_range is not None
    assert conflict.conflict_interval.intersection(conflict.previous_common_range) is None


DEMOS = {
    'joint_inference': demo_joint_inference,
    'authorization': demo_authorization,
    'statistic': demo_statistic,
    'exact': demo_exact,
    'sampled': demo_sampled,
    'witness': demo_witness,
    'exemplars': demo_exemplars,
    'localize': demo_localize,
    'ablate': demo_ablate,
    'standardize': demo_standardize,
    'sensitivity': demo_sensitivity,
    'approximate': demo_approximate,
}


def main():
    from argparse import ArgumentParser

    parser = ArgumentParser(description='Run one or all deterministic workflow examples.')
    parser.add_argument('workflow', choices=(*DEMOS, 'all'))
    selected = parser.parse_args().workflow
    names = DEMOS.keys() if selected == 'all' else (selected,)
    for name in names:
        DEMOS[name]()
        print(f'{name}: OK')


if __name__ == '__main__':
    main()
