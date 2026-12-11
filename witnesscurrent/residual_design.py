"""去采集条件残差的设计矩阵与批量最小二乘统计。

每个有效有序样本对 :math:`p=(i,j)` 是一条同权观测，设计列依次为

1. 左样本身份指示列（按有效身份排序，共 n 列）；
2. 右样本身份指示列（共 n 列）；
3. 具名冻结采集核列（0–16 列，对称核在两个方向取同一值）。

残差即原相似性减去这些列的最佳平方误差拟合。聚合端只累加 Gram 矩阵与
交叉乘积，从不物化任何一个完整核矩阵，也不持有整批原嵌入。
"""
from dataclasses import dataclass

from .residual_eigen import dot, fsum_finite, pseudoinverse_solve, quadratic, solve_batch


@dataclass(frozen=True)
class Layout:
    """设计矩阵的列布局。"""

    ids: tuple
    kernel_names: tuple

    @property
    def size(self):
        return len(self.ids)

    @property
    def columns(self):
        return 2 * self.size + len(self.kernel_names)

    def index(self, key):
        # 元组很短时 index 足够；联邦层另行维护映射做前置校验。
        return self.ids.index(key)

    def left_column(self, key):
        return self.index(key)

    def right_column(self, key):
        return self.size + self.index(key)

    def kernel_column(self, name):
        return 2 * self.size + self.kernel_names.index(name)


@dataclass(frozen=True)
class ResidualFit:
    """一次逻辑批两侧拟合的公开结果。"""

    layout: Layout
    beta_embedding: tuple
    beta_label: tuple
    embedding_residual_norm2: float
    label_residual_norm2: float
    embedding_identity_norm2: float
    label_identity_norm2: float
    embedding_sum_squares: float
    label_sum_squares: float
    cross_sum_squares: float
    observation_count: int


class BatchStats:
    """跨站累加 :math:`X^T X`、:math:`X^T y` 与标量平方和。

    每个分站只看到自己负责的观测行，把同一个累加器的分片副本回传后由
    协调端合并；合并顺序只影响浮点加法次序，全部使用精确求和辅助。
    """

    def __init__(self, layout):
        self.layout = layout
        width = layout.columns
        self.gram = [[0.0] * width for _ in range(width)]
        self.cross_embedding = [0.0] * width
        self.cross_label = [0.0] * width
        self.embedding_sq = 0.0
        self.label_sq = 0.0
        self.cross_sq = 0.0  # 原始相似性的点积 sum_p e_p y_p
        self.observation_count = 0

    def observe(self, left_key, right_key, kernel_values, embedding_similarity,
                label_similarity):
        layout = self.layout
        sparse = [(layout.left_column(left_key), 1.0),
                  (layout.right_column(right_key), 1.0)]
        if len(kernel_values) != len(layout.kernel_names):
            raise ValueError('collection kernel value count does not match layout')
        for name, value in zip(layout.kernel_names, kernel_values):
            sparse.append((layout.kernel_column(name), float(value)))
        gram = self.gram
        for a, xa in sparse:
            row = gram[a]
            for b, xb in sparse:
                row[b] += xa * xb
        for column, value in sparse:
            self.cross_embedding[column] += value * embedding_similarity
            self.cross_label[column] += value * label_similarity
        self.embedding_sq += embedding_similarity * embedding_similarity
        self.label_sq += label_similarity * label_similarity
        self.cross_sq += embedding_similarity * label_similarity
        self.observation_count += 1

    def merge(self, other):
        if other.layout != self.layout:
            raise ValueError('cannot merge stats built on different layouts')
        width = self.layout.columns
        for i in range(width):
            gram_row = self.gram[i]
            other_row = other.gram[i]
            for j in range(width):
                gram_row[j] += other_row[j]
            self.cross_embedding[i] += other.cross_embedding[i]
            self.cross_label[i] += other.cross_label[i]
        self.embedding_sq += other.embedding_sq
        self.label_sq += other.label_sq
        self.cross_sq += other.cross_sq
        self.observation_count += other.observation_count
        return self

    def finish(self):
        layout = self.layout
        width = layout.columns
        if self.observation_count == 0:
            raise ValueError('no effective observations were collected')
        beta_embedding, beta_label = solve_batch(
            self.gram, (self.cross_embedding, self.cross_label))
        # 残差平方和恒等式 ||r||^2 = y^T y - beta^T X^T y，残差与列空间正交。
        residual_embedding = self.embedding_sq - dot(beta_embedding,
                                                      self.cross_embedding)
        residual_label = self.label_sq - dot(beta_label, self.cross_label)
        identity_width = 2 * layout.size
        identity_gram = [row[:identity_width]
                         for row in self.gram[:identity_width]]
        beta_identity_embedding = pseudoinverse_solve(
            identity_gram, self.cross_embedding[:identity_width])
        beta_identity_label = pseudoinverse_solve(
            identity_gram, self.cross_label[:identity_width])
        identity_embedding = self.embedding_sq - quadratic(
            identity_gram, beta_identity_embedding)
        identity_label = self.label_sq - quadratic(
            identity_gram, beta_identity_label)
        return ResidualFit(
            layout,
            tuple(beta_embedding), tuple(beta_label),
            max(0.0, residual_embedding), max(0.0, residual_label),
            max(0.0, identity_embedding), max(0.0, identity_label),
            self.embedding_sq, self.label_sq, self.cross_sq,
            self.observation_count)

def fitted_value(layout, beta, left_key, right_key, kernel_values):
    """单条观测的拟合值 :math:`x_p^T beta`，供持有端本地复算残差。"""
    if len(kernel_values) != len(layout.kernel_names):
        raise ValueError('collection kernel value count does not match layout')
    terms = [beta[layout.left_column(left_key)],
             beta[layout.right_column(right_key)]]
    for name, value in zip(layout.kernel_names, kernel_values):
        terms.append(beta[layout.kernel_column(name)] * value)
    return fsum_finite(terms)
