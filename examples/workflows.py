"""Deterministic demonstrations through the public APIs."""
from contextlib import contextmanager
from math import isclose
from witnesscurrent import (RBF, Receipt, Sample, ablate_axes, approximate_mmd,
                            bandwidth_study, cohorts, exemplars, gram, kernel_mixture,
                            linear, localize, median_bandwidth, mmd, permutation_test,
                            random_features, standardize_pooled, witness, witness_identity)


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


def _residual_inputs(kernel_builders=(None,), mapping=None, embeddings=None, labels=None):
    from examples.residual_fixture import (EMBEDDINGS, LABELS, EMBEDDING_BANDWIDTH,
                                           LABEL_BANDWIDTH, IDS, collection_kernels,
                                           evidence_receipts, kernel_site, stations,
                                           unordered_pairs)
    embeddings = embeddings or EMBEDDINGS
    labels = labels or LABELS
    builders = tuple(kernel_site if builder is None else builder
                     for builder in kernel_builders)
    mapping = mapping or {'alpha': IDS[:3], 'beta': IDS[3:]}
    kernels = collection_kernels(*builders)
    return dict(
        stations=stations(mapping, embeddings, labels),
        declared_pairs=unordered_pairs(),
        collection_kernels=kernels,
        embedding_bandwidth=EMBEDDING_BANDWIDTH,
        label_bandwidth=LABEL_BANDWIDTH,
        embedding_receipts=evidence_receipts(embeddings, EMBEDDING_BANDWIDTH),
        label_receipts=evidence_receipts(labels, LABEL_BANDWIDTH),
    )


def demo_residual_alignment():
    """正常路径：对齐值匹配集中式 oracle，梯度按身份交还且有限差分一致。"""
    from witnesscurrent import run_batch
    from examples.residual_fixture import (EMBEDDINGS, LABELS, kernel_batch, kernel_site,
                                           oracle_alignment, EMBEDDING_BANDWIDTH,
                                           LABEL_BANDWIDTH)
    result = run_batch(**_residual_inputs((kernel_site, kernel_batch)))
    assert result.ok and -1.0 <= result.alignment <= 1.0
    reference = oracle_alignment(EMBEDDINGS, LABELS, (kernel_site, kernel_batch),
                                 EMBEDDING_BANDWIDTH, LABEL_BANDWIDTH)
    assert abs(result.alignment - reference) < 1e-9
    # 每个有效身份恰好收到一条梯度，维度与原嵌入一致。
    gradients = {}
    for delivery in result.deliveries:
        for sample_id, vector in delivery.gradients:
            assert sample_id not in gradients and len(vector) == 2
            gradients[sample_id] = vector
    assert set(gradients) == set(EMBEDDINGS)
    # 有限差分校验一个分量的解析梯度。
    sample, axis = 's2', 0
    epsilon = 1e-4
    perturbed_up = {key: list(value) for key, value in EMBEDDINGS.items()}
    perturbed_down = {key: list(value) for key, value in EMBEDDINGS.items()}
    perturbed_up[sample][axis] += epsilon
    perturbed_down[sample][axis] -= epsilon
    inputs_up = _residual_inputs((kernel_site, kernel_batch), embeddings=perturbed_up)
    inputs_down = _residual_inputs((kernel_site, kernel_batch), embeddings=perturbed_down)
    numeric = (run_batch(**inputs_up).alignment
               - run_batch(**inputs_down).alignment) / (2 * epsilon)
    assert abs(numeric - gradients[sample][axis]) < 1e-6


def demo_residual_repartition():
    """改分站、改回包顺序后状态一致，对齐与梯度满足题面容差。"""
    from witnesscurrent import run_batch
    from examples.residual_fixture import default_station_maps, tolerance
    mappings = default_station_maps()
    results = [run_batch(**_residual_inputs(mapping=mapping)) for mapping in mappings]
    shuffled = _residual_inputs(mapping=mappings[0])
    shuffled['declared_pairs'] = tuple(reversed(shuffled['declared_pairs']))
    results.append(run_batch(**shuffled))
    assert all(result.ok for result in results)
    alignments = [result.alignment for result in results]
    assert max(alignments) - min(alignments) < tolerance(alignments)
    gradient_sets = []
    for result in results:
        merged = {}
        for delivery in result.deliveries:
            merged.update(dict(delivery.gradients))
        gradient_sets.append(merged)
    for sample in gradient_sets[0]:
        for axis in range(2):
            values = [gradients[sample][axis] for gradients in gradient_sets]
            assert max(values) - min(values) < tolerance(values)


def demo_residual_equivalence():
    """零方向、重复方向、改名、非零尺度变换都不改变结果。"""
    from witnesscurrent import CollectionKernel, run_batch
    from examples.residual_fixture import (kernel_batch, kernel_batch_scaled, kernel_site,
                                           receipts_for, unordered_pairs)
    base = run_batch(**_residual_inputs((kernel_site, kernel_batch)))
    base_align = base.alignment
    site_receipts = receipts_for(kernel_site)
    batch_receipts = receipts_for(kernel_batch)

    def run_with(kernels):
        inputs = _residual_inputs()
        inputs['collection_kernels'] = tuple(
            CollectionKernel(name, receipts) for name, receipts in kernels)
        return run_batch(**inputs)

    # 追加一个零方向：零列不参与解释，对齐值不变。
    zero_receipts = tuple(Receipt(left, right, 0.0)
                          for left, right in unordered_pairs())
    with_zero = run_with((('site', site_receipts), ('batch', batch_receipts),
                          ('zero', zero_receipts)))
    # 追加一个与 site 完全重复的方向（改名）：零空间剔除，结果不变。
    duplicate = run_with((('site', site_receipts), ('batch', batch_receipts),
                          ('site_alias', site_receipts)))
    # 仅改名：同一核换名字，结果不变。
    renamed = run_with((('site_renamed', site_receipts),
                        ('batch_renamed', batch_receipts)))
    # 非零尺度变换：batch 整体乘 2.5，张成方向不变，结果不变。
    scaled = run_with((('site', site_receipts),
                       ('batch_scaled', receipts_for(kernel_batch_scaled))))
    for result in (with_zero, duplicate, renamed, scaled):
        assert result.ok and abs(result.alignment - base_align) < 1e-10


def demo_residual_near_independent():
    """两项条件即使极接近，只要仍是两个独立方向就都参与解释。"""
    from math import cos
    from witnesscurrent import run_batch
    from witnesscurrent.residual_eigen import rank_count
    from examples.residual_fixture import kernel_site, unordered_pairs
    near = lambda left, right: kernel_site(left, right) + 1e-4 * cos(
        sum(map(ord, left)) + sum(map(ord, right)))
    single = run_batch(**_residual_inputs((kernel_site,)))
    pair = run_batch(**_residual_inputs((kernel_site, near)))
    assert single.ok and pair.ok and -1.0 <= pair.alignment <= 1.0
    # 两个独立采集列使设计 Gram 比单核多一个非零（高于秩容差的）特征方向。
    single_gram = _kernel_column_gram((kernel_site,))
    pair_gram = _kernel_column_gram((kernel_site, near))
    assert rank_count(pair_gram) == rank_count(single_gram) + 1


def _kernel_column_gram(builders):
    """仅由采集核列构造的 Gram，用于公开验证两方向的数值独立性。"""
    from examples.residual_fixture import unordered_pairs
    pairs = unordered_pairs()
    # 每个无序对展开为两个有序方向，与协议观测口径保持一致。
    rows = []
    for left, right in pairs:
        rows.append([builder(left, right) for builder in builders])
        if left != right:
            rows.append([builder(right, left) for builder in builders])
    width = len(builders)
    return [[sum(row[t] * row[u] for row in rows) for u in range(width)]
            for t in range(width)]


def demo_residual_not_collected():
    """未收齐回执：分别报告 not_collected，不返回对齐值和梯度。"""
    from witnesscurrent import NOT_COLLECTED, run_batch
    inputs = _residual_inputs()
    inputs['embedding_receipts'] = inputs['embedding_receipts'][:-2]
    result = run_batch(**inputs)
    assert result.status == NOT_COLLECTED and not result.ok
    assert result.alignment is None and result.deliveries == () and result.reasons


def demo_residual_conflict():
    """证据冲突：双向回执数值不一致或嵌入标签证据不符，报 evidence_conflict。"""
    from witnesscurrent import EVIDENCE_CONFLICT, Receipt, run_batch
    from examples.residual_fixture import unordered_pairs
    inputs = _residual_inputs()
    receipts = list(inputs['embedding_receipts'])
    target = unordered_pairs()[1]
    receipts.append(Receipt(target[0], target[1], 0.12345))  # 与真实高斯值冲突
    inputs['embedding_receipts'] = tuple(receipts)
    result = run_batch(**inputs)
    assert result.status == EVIDENCE_CONFLICT and result.alignment is None
    # 采集核双向值不一致也是冲突。
    inputs = _residual_inputs()
    kernel_receipts = list(inputs['collection_kernels'][0].receipts)
    kernel_receipts.append(Receipt(target[0], target[1], 0.999))
    inputs['collection_kernels'] = (
        __import__('witnesscurrent').CollectionKernel(
            'site', tuple(kernel_receipts)),) + inputs['collection_kernels'][1:]
    conflict = run_batch(**inputs)
    assert conflict.status == EVIDENCE_CONFLICT


def demo_residual_no_signal():
    """任一侧无剩余信号时报告 no_residual_signal，不返回对齐值和梯度。"""
    from witnesscurrent import NO_RESIDUAL_SIGNAL, run_batch
    from examples.residual_fixture import IDS

    # 构造嵌入相似度恒为常数的一批嵌入（所有嵌入相同，RBF 自/互相似度均为
    # exp(0)=1）。不带采集核时，常数相似度完全落在身份截距列空间内，残差
    # 严格为零，其 RMS 低于万亿分之一阈值。
    constant = {sample: (0.7, 0.7) for sample in IDS}
    result = run_batch(**_residual_inputs(kernel_builders=(), embeddings=constant))
    assert result.status == NO_RESIDUAL_SIGNAL
    assert result.alignment is None and result.deliveries == () and result.reasons
    assert any('rms' in reason for reason in result.reasons)


def demo_residual_privacy():
    """隐私边界：跨站消息只含逐对标量/差向量，无整批嵌入或完整核矩阵。"""
    from witnesscurrent import run_batch
    result = run_batch(**_residual_inputs())
    assert result.ok
    for message in result.privacy_ledger:
        kind, source, target, pair, scale, delta = message
        assert kind == 'gradient'
        assert isinstance(pair, tuple) and len(pair) == 2
        assert isinstance(scale, float) and len(delta) == 2  # 逐对差向量，非整批嵌入
    # 台账只记录跨站梯度消息，数量不超过跨站有序观测数。
    assert len(result.privacy_ledger) <= len(_residual_inputs()['declared_pairs'])


DEMOS = {
    'joint_inference': demo_joint_inference,
    'residual_alignment': demo_residual_alignment,
    'residual_repartition': demo_residual_repartition,
    'residual_equivalence': demo_residual_equivalence,
    'residual_near_independent': demo_residual_near_independent,
    'residual_not_collected': demo_residual_not_collected,
    'residual_conflict': demo_residual_conflict,
    'residual_no_signal': demo_residual_no_signal,
    'residual_privacy': demo_residual_privacy,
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
