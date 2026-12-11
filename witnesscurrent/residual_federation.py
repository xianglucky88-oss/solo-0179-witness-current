"""分站联邦下的去采集条件剩余相似性对齐。

协议角色

* 持有端（:class:`StationInput`）：保存本站有效样本的原嵌入与标签，只暴露
  声明样本对上的核值、差向量聚合与按外站身份汇总的梯度消息；
* 协调端（:func:`run_batch`）：校验回执、累加 Gram 统计量、求两侧残差与
  对齐值，并把嵌入梯度按有效样本身份路由回持有端。

隐私边界（由 ``privacy_ledger`` 与 :class:`~witnesscurrent.residual_design.BatchStats`
共同保证）：任何一端都不会收到整批原嵌入或任一完整核矩阵；跨站消息只有
逐对核标量、逐对差向量和逐外站身份的聚合向量。
"""
from dataclasses import dataclass
from math import isfinite, sqrt

from .gaussian import RBF
from .residual_design import BatchStats, Layout, fitted_value
from .residual_eigen import fsum_finite
from .residual_status import (ALIGNED, EVIDENCE_CONFLICT, NO_RESIDUAL_SIGNAL,
                              NOT_COLLECTED, NORM_RATIO_LIMIT, RMS_LIMIT,
                              BatchResult, GradientDelivery)

MAX_KERNELS = 16


@dataclass(frozen=True)
class CollectionKernel:
    """一项具名、冻结、对称的采集条件核（描述全批样本对）。"""

    name: str
    receipts: tuple  # (Receipt, ...)，按无序样本对给出


@dataclass(frozen=True)
class Receipt:
    """一个样本对方向的回执；无序对的两个方向可互为回执。"""

    left: str
    right: str
    value: float

    def __post_init__(self):
        if (not isinstance(self.left, str) or not self.left
                or not isinstance(self.right, str) or not self.right
                or not isfinite(float(self.value))):
            raise ValueError('invalid receipt')
        object.__setattr__(self, 'value', float(self.value))


@dataclass(frozen=True)
class StationInput:
    """一个采集站持有的有效样本分片。"""

    station: str
    sample_ids: tuple
    embeddings: tuple     # 与 sample_ids 对齐的向量元组
    labels: tuple         # 与 sample_ids 同维度的标签向量元组

    def __post_init__(self):
        ids, embeddings, labels = tuple(self.sample_ids), tuple(self.embeddings), tuple(self.labels)
        if (not isinstance(self.station, str) or not self.station
                or not ids or len(ids) != len(embeddings) or len(ids) != len(labels)):
            raise ValueError('invalid station shard')
        if len(set(ids)) != len(ids):
            raise ValueError('duplicate sample id within a station')
        checked_embeddings, checked_labels = [], []
        embedding_dims, label_dims = set(), set()
        for vector in embeddings:
            shape = tuple(map(float, vector))
            if not 1 <= len(shape) <= 128 or any(not isfinite(x) or abs(x) > 1e50 for x in shape):
                raise ValueError('invalid embedding observation')
            embedding_dims.add(len(shape))
        for vector in labels:
            shape = tuple(map(float, vector))
            if not 1 <= len(shape) <= 128 or any(not isfinite(x) or abs(x) > 1e50 for x in shape):
                raise ValueError('invalid label observation')
            label_dims.add(len(shape))
        if len(embedding_dims) != 1 or len(label_dims) != 1:
            raise ValueError('embeddings and labels each require a common dimension')
        for vector in embeddings:
            checked_embeddings.append(tuple(map(float, vector)))
        for vector in labels:
            checked_labels.append(tuple(map(float, vector)))
        object.__setattr__(self, 'sample_ids', ids)
        object.__setattr__(self, 'embeddings', tuple(checked_embeddings))
        object.__setattr__(self, 'labels', tuple(checked_labels))


def _failure(status, reasons, ledger=()):
    return BatchResult(status, None, (), tuple(reasons), None, tuple(ledger))


def _pair_key(left, right):
    return (left, right) if left <= right else (right, left)


def _receipt_map(receipts):
    mapped = {}
    for receipt in receipts:
        mapped.setdefault(_pair_key(receipt.left, receipt.right), []).append(receipt)
    return mapped


def run_batch(stations, declared_pairs, collection_kernels, embedding_bandwidth,
              label_bandwidth, *, padding_ids=(), embedding_receipts=(),
              label_receipts=()):
    """执行一次逻辑训练批，返回 :class:`BatchResult`。

    stations: ``StationInput`` 序列；declared_pairs: 调用方声明应收的无序
    样本对（含对角项）；collection_kernels: 0–16 个 :class:`CollectionKernel`；
    两侧相似度各用调用方给定带宽的现有高斯核 :class:`~witnesscurrent.gaussian.RBF`。
    """
    ledger = []
    stations = tuple(stations)
    collection_kernels = tuple(collection_kernels)
    declared_pairs = tuple(_pair_key(left, right) for left, right in declared_pairs)
    padding = frozenset(padding_ids)

    # ---- 输入结构校验 -------------------------------------------------
    if not stations or len({station.station for station in stations}) != len(stations):
        return _failure(EVIDENCE_CONFLICT, ['station ids must be present and unique'], ledger)
    owner, embedding_at, label_at = {}, {}, {}
    embedding_dims, label_dims = set(), set()
    for station in stations:
        for sample_id, embedding, label in zip(station.sample_ids, station.embeddings,
                                               station.labels):
            if sample_id in owner:
                return _failure(EVIDENCE_CONFLICT,
                                [f'sample {sample_id} registered at multiple stations'], ledger)
            owner[sample_id] = station.station
            embedding_at[(station.station, sample_id)] = embedding
            label_at[(station.station, sample_id)] = label
            embedding_dims.add(len(embedding))
            label_dims.add(len(label))
    valid_ids = frozenset(owner)
    if len(embedding_dims) != 1 or len(label_dims) != 1:
        return _failure(EVIDENCE_CONFLICT,
                        ['embedding or label dimensions differ across stations'], ledger)
    embedding_dim = next(iter(embedding_dims))
    if padding & valid_ids:
        return _failure(EVIDENCE_CONFLICT, ['padding id overlaps an effective sample'], ledger)
    if not 0 <= len(collection_kernels) <= MAX_KERNELS:
        return _failure(EVIDENCE_CONFLICT,
                        [f'at most {MAX_KERNELS} named collection kernels are allowed'], ledger)
    kernel_names = [kernel.name for kernel in collection_kernels]
    if len(set(kernel_names)) != len(kernel_names) or any(not name for name in kernel_names):
        return _failure(EVIDENCE_CONFLICT, ['collection kernel names must be non-empty and unique'],
                        ledger)
    if len(set(declared_pairs)) != len(declared_pairs):
        return _failure(EVIDENCE_CONFLICT, ['declared pairs must be unique'], ledger)
    if not declared_pairs:
        return _failure(NOT_COLLECTED, ['no effective pair was declared'], ledger)
    for left, right in declared_pairs:
        if left not in valid_ids or right not in valid_ids:
            return _failure(EVIDENCE_CONFLICT,
                            [f'pair {(left, right)} references an unknown or padding sample'],
                            ledger)

    # ---- 回执齐全性与证据一致性 ---------------------------------------
    def check_coverage(mapped, label, expect_symmetric):
        reasons = []
        seen = set(mapped)
        missing = [pair for pair in declared_pairs if pair not in seen]
        if missing:
            reasons.append(f'{label}: missing receipts for {len(missing)} declared pairs')
        extra = [pair for pair in seen if pair not in set(declared_pairs)]
        if extra:
            reasons.append(f'{label}: receipts reference pairs outside the declaration')
        for pair, group in mapped.items():
            if pair in padding:
                reasons.append(f'{label}: padding must not enter the alignment')
            values = {receipt.value for receipt in group}
            if expect_symmetric and len(values) != 1:
                reasons.append(f'{label}: conflicting values on pair {pair}')
        return reasons

    kernel_maps = []
    for kernel in collection_kernels:
        mapped = _receipt_map(kernel.receipts)
        kernel_maps.append(mapped)
        reasons = check_coverage(mapped, f'kernel {kernel.name}', True)
        if reasons:
            status = EVIDENCE_CONFLICT if any('outside' in r or 'padding' in r or
                                              'conflicting' in r for r in reasons) \
                else NOT_COLLECTED
            return _failure(status, reasons, ledger)

    embedding_map = _receipt_map(embedding_receipts)
    label_map = _receipt_map(label_receipts)
    for mapped, label in ((embedding_map, 'embedding'), (label_map, 'label')):
        reasons = check_coverage(mapped, label, False)
        if reasons:
            status = EVIDENCE_CONFLICT if any('outside' in r or 'padding' in r or
                                              'conflicting' in r for r in reasons) \
                else NOT_COLLECTED
            return _failure(status, reasons, ledger)

    # ---- 建立逐对高斯相似度会话（双方各持一端，只交换标量/差向量） ----
    # 会话按无序对索引；非对角无序对的两个方向共享同一高斯值（核对称），
    # 仅差向量随方向取反。回执按无序对去重，两方向数值相同只计一次。
    embedding_kernel = RBF(embedding_bandwidth)
    label_kernel = RBF(label_bandwidth)
    sessions = {}
    for pair in declared_pairs:
        left, right = pair
        left_owner, right_owner = owner[left], owner[right]
        left_embedding = embedding_at[(left_owner, left)]
        right_embedding = embedding_at[(right_owner, right)]
        left_label = label_at[(left_owner, left)]
        right_label = label_at[(right_owner, right)]
        if len(left_embedding) != len(right_embedding) or len(left_label) != len(right_label):
            return _failure(EVIDENCE_CONFLICT,
                            [f'pair {pair} joins incompatible evidence dimensions'], ledger)
        embedding_similarity = embedding_kernel(left_embedding, right_embedding)
        label_similarity = label_kernel(left_label, right_label)
        delta = tuple(a - b for a, b in zip(left_embedding, right_embedding))
        sessions[pair] = (embedding_similarity, label_similarity, delta,
                          left_owner, right_owner)
        # 嵌入/标签证据回执：两个方向互为回执，数值必须一致。
        for mapped, observed, name in ((embedding_map, embedding_similarity, 'embedding'),
                                       (label_map, label_similarity, 'label')):
            for receipt in mapped.get(pair, ()):
                if abs(receipt.value - observed) > 1e-12 * max(1.0, abs(observed)):
                    return _failure(EVIDENCE_CONFLICT,
                                    [f'{name} evidence disagrees on pair {pair}'], ledger)

    # 展开为全部有效有序观测：非对角无序对给 (i,j) 与 (j,i) 两条同权观测，
    # 对角无序对给一条。每条观测记录其无序会话键与方向符号。
    observations = []
    for pair in declared_pairs:
        left, right = pair
        observations.append((left, right, pair, 1.0))
        if left != right:
            observations.append((right, left, pair, -1.0))

    # ---- 分站累加 Gram 统计量（不物化完整核矩阵） --------------------
    ordered_ids = tuple(sorted(valid_ids))
    layout = Layout(ordered_ids, tuple(kernel_names))
    per_station_stats = {station.station: BatchStats(layout) for station in stations}
    for left, right, pair, _direction in observations:
        embedding_similarity, label_similarity, _, _, _ = sessions[pair]
        kernel_values = tuple(mapped[pair][0].value for mapped in kernel_maps)
        # 每条有序观测按左样本持有端归属，同权且只计一次。
        stats = per_station_stats[owner[left]]
        stats.observe(left, right, kernel_values, embedding_similarity, label_similarity)
    aggregate = BatchStats(layout)
    for station in stations:
        aggregate.merge(per_station_stats[station.station])
    fit = aggregate.finish()

    # ---- 无剩余信号判定 ----------------------------------------------
    count = fit.observation_count
    no_signal_reasons = []
    for side, residual_norm2, identity_norm2 in (
            ('embedding', fit.embedding_residual_norm2, fit.embedding_identity_norm2),
            ('label', fit.label_residual_norm2, fit.label_identity_norm2)):
        residual_rms = sqrt(residual_norm2 / count)
        identity_norm = sqrt(identity_norm2)
        if residual_rms <= RMS_LIMIT:
            no_signal_reasons.append(f'{side}: residual rms {residual_rms:.3g} <= {RMS_LIMIT:g}')
        if identity_norm > 0.0 and sqrt(residual_norm2) <= NORM_RATIO_LIMIT * identity_norm:
            no_signal_reasons.append(
                f'{side}: residual norm within 1e-8 of identity-only residual norm')
    if no_signal_reasons:
        return _failure(NO_RESIDUAL_SIGNAL, no_signal_reasons, ledger)

    # ---- 对齐值：两侧剩余相似性的夹角余弦 ----------------------------
    beta_e, beta_y = fit.beta_embedding, fit.beta_label
    cross_e, cross_y = aggregate.cross_embedding, aggregate.cross_label
    gram = aggregate.gram
    # r_e^T r_y = e^T y - beta_e^T X^T y - beta_y^T X^T e
    #             + beta_e^T (X^T X) beta_y
    fitted_cross = (
        fsum_finite(beta_e[j] * cross_y[j] for j in range(layout.columns))
        + fsum_finite(beta_y[j] * cross_e[j] for j in range(layout.columns))
        - fsum_finite(beta_e[j]
                      * fsum_finite(gram[j][k] * beta_y[k] for k in range(layout.columns))
                      for j in range(layout.columns)))
    residual_dot = fit.cross_sum_squares - fitted_cross
    norm_e = sqrt(fit.embedding_residual_norm2)
    norm_y = sqrt(fit.label_residual_norm2)
    alignment = residual_dot / (norm_e * norm_y)
    if not isfinite(alignment):
        return _failure(NO_RESIDUAL_SIGNAL, ['alignment denominator collapsed'], ledger)

    # ---- 原嵌入梯度（标签与采集核固定），按身份回传持有端 ------------
    accumulators = {station.station: {sample_id: [0.0] * embedding_dim
                                      for sample_id in station.sample_ids}
                    for station in stations}
    # C = d / (ne ny)，d = ry^T re，ne^2 = re^T re；ny 与原嵌入无关。
    # dC/d(re_p) = ry_p/(ne ny) - d re_p / (ne^3 ny)
    #            = ry_p/(ne ny) - (C/ne^2) re_p
    c_base = alignment / fit.embedding_residual_norm2
    for left, right, pair, direction in observations:
        embedding_similarity, label_similarity, base_delta, _session_left_owner, \
            _session_right_owner = sessions[pair]
        # 反向有序观测的差向量取反；高斯相似度因核对称保持不变。
        delta = tuple(direction * step for step in base_delta)
        # 采集核对称，两方向同值；但身份效应按当前有序方向的左右样本取值，
        # 因此残差必须就 (left, right) 本方向重算，不能复用规范方向的拟合。
        kernel_values = tuple(mapped[pair][0].value for mapped in kernel_maps)
        residual_e = embedding_similarity - fitted_value(
            layout, beta_e, left, right, kernel_values)
        residual_y = label_similarity - fitted_value(
            layout, beta_y, left, right, kernel_values)
        # g_s_p = dC/ds_p（不含带宽因子）；ds/de_i = -s_p Delta/h^2，
        # ds/de_j = +s_p Delta/h^2，其中 Delta = e_i - e_j。
        g_s = residual_y / (norm_e * norm_y) - c_base * residual_e
        if not isfinite(g_s):
            return _failure(EVIDENCE_CONFLICT,
                            [f'non-finite gradient coefficient on pair {pair}'], ledger)
        if left == right:
            continue  # 对角项差向量为零，对嵌入梯度无贡献。
        scale = g_s * embedding_similarity / embedding_bandwidth ** 2
        left_owner, right_owner = owner[left], owner[right]
        if left_owner == right_owner:
            target = accumulators[left_owner]
            for axis, step in enumerate(delta):
                target[left][axis] -= scale * step
                target[right][axis] += scale * step
        else:
            ledger.append(('gradient', left_owner, right_owner, (left, right),
                           scale, tuple(delta)))
            left_target = accumulators[left_owner]
            right_target = accumulators[right_owner]
            for axis, step in enumerate(delta):
                left_target[left][axis] -= scale * step
                right_target[right][axis] += scale * step

    deliveries = tuple(
        GradientDelivery(
            station.station,
            tuple((sample_id, tuple(accumulators[station.station][sample_id]))
                  for sample_id in station.sample_ids))
        for station in stations)
    return BatchResult(ALIGNED, alignment, deliveries, (), fit, tuple(ledger))
