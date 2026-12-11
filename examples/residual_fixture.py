"""去采集条件对齐演示的确定性夹具与集中式 oracle。

oracle 在一个可信的内存视图里直接构建设计矩阵与完整核值，仅用于校验联邦
``run_batch`` 的结果；它不参与生产协议，也不满足生产端的隐私边界。
"""
from math import exp, sin, cos, sqrt

from witnesscurrent import CollectionKernel, Receipt, StationInput
from witnesscurrent.residual_eigen import pseudoinverse_solve

IDS = ('s1', 's2', 's3', 's4', 's5', 's6')
EMBEDDINGS = {
    's1': (0.0, 1.0), 's2': (1.0, 2.0), 's3': (2.0, 0.5),
    's4': (0.5, 3.0), 's5': (3.0, 2.0), 's6': (2.5, 1.2),
}
LABELS = {
    's1': (0.2, 0.9), 's2': (1.1, 1.8), 's3': (2.3, 0.4),
    's4': (0.4, 2.6), 's5': (2.8, 2.1), 's6': (2.2, 1.4),
}
EMBEDDING_BANDWIDTH = 1.7
LABEL_BANDWIDTH = 2.1


def gaussian(left, right, bandwidth):
    return exp(-0.5 * sum((a - b) ** 2 for a, b in zip(left, right))
               / bandwidth ** 2)


def kernel_site(left, right):
    seed = sum(ord(char) for char in left) + sum(ord(char) for char in right)
    return 0.5 + 0.3 * sin(seed)


def kernel_batch(left, right):
    seed = sum(ord(char) for char in left) + sum(ord(char) for char in right)
    # 与 site 接近但保持明确独立的第二个采集条件方向。
    return kernel_site(left, right) + 1e-3 * cos(seed + 0.7)


def kernel_batch_scaled(left, right):
    # 非零尺度变换：数学上与 batch 张成同一方向，结果必须不变。
    return 2.5 * kernel_batch(left, right)


def unordered_pairs(ids=IDS):
    return tuple((ids[i], ids[j]) for i in range(len(ids))
                 for j in range(i, len(ids)))


def receipts_for(values_on_pair):
    """把逐无序对标量函数包装成双向回执（对角只给一条）。"""
    receipts = []
    for left, right in unordered_pairs():
        value = values_on_pair(left, right)
        receipts.append(Receipt(left, right, value))
        if left != right:
            receipts.append(Receipt(right, left, value))
    return tuple(receipts)


def evidence_receipts(table, bandwidth):
    return receipts_for(lambda left, right: gaussian(table[left], table[right],
                                                     bandwidth))


def collection_kernels(*builders, names=('site', 'batch', 'batch_alt', 'extra')):
    return tuple(CollectionKernel(name, receipts_for(builder))
                 for name, builder in zip(names, builders))


def stations(mapping, embeddings=EMBEDDINGS, labels=LABELS):
    return tuple(
        StationInput(name, tuple(members),
                     tuple(embeddings[sample] for sample in members),
                     tuple(labels[sample] for sample in members))
        for name, members in mapping.items())


def default_station_maps():
    return (
        {'alpha': IDS[:3], 'beta': IDS[3:]},
        {'alpha': IDS[:4], 'beta': IDS[4:]},
        {'alpha': IDS[::2], 'beta': IDS[1::2]},
    )


def oracle_alignment(embeddings, labels, kernel_builders, embedding_bandwidth,
                     label_bandwidth):
    """集中式参考：显式构建设计矩阵，求两侧残差与夹角余弦。"""
    ordered = tuple(sorted(embeddings))
    size = len(ordered)
    position = {sample: index for index, sample in enumerate(ordered)}
    rows, embedding_side, label_side = [], [], []
    for left in ordered:
        for right in ordered:  # 全部有效有序观测（含对角）。
            row = [0.0] * (2 * size + len(kernel_builders))
            row[position[left]] = 1.0
            row[size + position[right]] = 1.0
            for offset, builder in enumerate(kernel_builders):
                row[2 * size + offset] = builder(left, right)
            rows.append(row)
            embedding_side.append(gaussian(embeddings[left], embeddings[right],
                                           embedding_bandwidth))
            label_side.append(gaussian(labels[left], labels[right],
                                       label_bandwidth))
    width = len(rows[0])
    gram = [[sum(row[t] * row[u] for row in rows) for u in range(width)]
            for t in range(width)]
    cross_embedding = [sum(row[t] * value for row, value in
                           zip(rows, embedding_side)) for t in range(width)]
    cross_label = [sum(row[t] * value for row, value in
                       zip(rows, label_side)) for t in range(width)]
    beta_embedding = pseudoinverse_solve(gram, cross_embedding)
    beta_label = pseudoinverse_solve(gram, cross_label)
    residual_embedding = [
        value - sum(row[t] * beta_embedding[t] for t in range(width))
        for row, value in zip(rows, embedding_side)]
    residual_label = [
        value - sum(row[t] * beta_label[t] for t in range(width))
        for row, value in zip(rows, label_side)]
    norm_embedding = sqrt(sum(value * value for value in residual_embedding))
    norm_label = sqrt(sum(value * value for value in residual_label))
    dot_product = sum(a * b for a, b in zip(residual_embedding, residual_label))
    return dot_product / (norm_embedding * norm_label)


def tolerance(reference_values):
    """题面容差：1e-6 * max(参考绝对值和, 1)。"""
    return 1e-6 * max(sum(abs(value) for value in reference_values), 1.0)
