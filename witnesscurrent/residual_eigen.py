"""秩揭示的对称矩阵求解（纯标准库）。

联邦聚合只能暴露 Gram 统计量 :math:`G = X^\\!T X`，不能暴露完整设计矩阵，
因此所有最小二乘都在对称 Gram 上求解。求解器使用经典循环 Jacobi 特征
分解：按总非对角能量作为收敛准则，每次旋转严格保持对称与正交，数值稳定
且同时给出全部特征向量。配合机器精度级的绝对奇异值截断，精确零方向与
完全重复方向被剔除，而仅相差有限精度舍入的两个近线性无关方向仍被视为
独立方向。
"""
from math import isfinite, sqrt
from sys import float_info

_EPS = float_info.epsilon


def symmetric_eig(matrix, *, max_sweeps=400):
    """实对称矩阵的 Jacobi 特征分解。

    返回 ``(特征值, 特征向量行表)``，其中 ``vectors[k]`` 是对应第 ``k`` 个
    （升序）特征值的单位特征向量，以行存放。
    """
    size = len(matrix)
    if size == 0:
        return (), ()
    a = [list(map(float, row)) for row in matrix]
    # v 累积正交变换，使 a = v^T 原矩阵 v；特征向量是 v 的列。
    v = [[1.0 if i == j else 0.0 for j in range(size)] for i in range(size)]
    frobenius2 = sum(a[i][j] * a[i][j] for i in range(size) for j in range(size))
    for _ in range(max_sweeps):
        off2 = sum(a[i][j] * a[i][j] for i in range(size)
                   for j in range(size) if i != j)
        if off2 <= _EPS * _EPS * max(frobenius2, 1e-300):
            break
        for p in range(size - 1):
            for q in range(p + 1, size):
                apq = a[p][q]
                if apq == 0.0:
                    continue
                app, aqq = a[p][p], a[q][q]
                tau = (aqq - app) / (2.0 * apq)
                if tau >= 0.0:
                    t = 1.0 / (tau + sqrt(1.0 + tau * tau))
                else:
                    t = -1.0 / (-tau + sqrt(1.0 + tau * tau))
                c = 1.0 / sqrt(1.0 + t * t)
                s = t * c
                a[p][p] = app - t * apq
                a[q][q] = aqq + t * apq
                a[p][q] = a[q][p] = 0.0
                for k in range(size):
                    if k != p and k != q:
                        akp, akq = a[k][p], a[k][q]
                        a[k][p] = a[p][k] = c * akp - s * akq
                        a[k][q] = a[q][k] = s * akp + c * akq
                # v 的列同步右乘旋转矩阵。
                for k in range(size):
                    vkp, vkq = v[k][p], v[k][q]
                    v[k][p] = c * vkp - s * vkq
                    v[k][q] = s * vkp + c * vkq
    order = sorted(range(size), key=lambda i: a[i][i])
    values = tuple(a[i][i] for i in order)
    # 转置：第 k 个特征向量取 v 的第 order[k] 列，按行返回。
    basis = tuple(tuple(v[i][order[k]] for i in range(size))
                  for k in range(size))
    return values, basis


def _cutoff(values):
    # 数值线性代数标准的相对谱尺度秩容差（numpy.linalg.lstsq 的 rcond 口径）。
    # 精确零方向与完全重复方向的特征值只剩机器精度级舍入噪声，低于
    # n·eps·lambda_max 被剔除；只要两方向实际定义独立子空间，其非零特征值
    # 显著高于该阈值，即使夹角很小仍参与拟合。该口径同时保证：仅相差浮点
    # 累加次序（相对扰动 ~eps）的等价 Gram 得到同一数值秩与稳定的最小范数解。
    scale = max((abs(value) for value in values), default=0.0)
    return _EPS * max(len(values), 1) * max(scale, 1.0)


def pseudoinverse_solve(gram, rhs):
    """求解 ``gram @ beta = rhs``，零空间方向取零系数（秩揭示最小范数解）。

    截断阈值随矩阵规模按机器精度取绝对口径：精确零方向与完全重复方向
    （特征值只剩舍入噪声）被剔除；只要两方向实际定义独立子空间，即使夹角
    极小，其非零特征值仍显著高于截断而参与拟合。
    """
    size = len(gram)
    if size == 0:
        return ()
    values, basis = symmetric_eig(gram)
    threshold = _cutoff(values)
    beta = [0.0] * size
    for eigenvalue, vector in zip(values, basis):
        if eigenvalue <= threshold:
            continue
        projection = sum(vector[j] * rhs[j] for j in range(size))
        share = projection / eigenvalue
        for j in range(size):
            beta[j] += share * vector[j]
    return tuple(beta)


def rank_count(gram):
    """按与 :func:`pseudoinverse_solve` 相同的截断口径返回数值秩。"""
    if not gram:
        return 0
    values, _ = symmetric_eig(gram)
    threshold = _cutoff(values)
    return sum(1 for value in values if value > threshold)


def solve_batch(gram, targets):
    """同一 Gram 下对多个右端项批量求解，返回系数行表。"""
    size = len(gram)
    if size == 0:
        return tuple(() for _ in targets)
    values, basis = symmetric_eig(gram)
    threshold = _cutoff(values)
    kept = [(value, vector) for value, vector in zip(values, basis)
            if value > threshold]
    results = []
    for target in targets:
        beta = [0.0] * size
        for eigenvalue, vector in kept:
            projection = sum(vector[j] * target[j] for j in range(size))
            share = projection / eigenvalue
            for j in range(size):
                beta[j] += share * vector[j]
        results.append(tuple(beta))
    return tuple(results)


def quadratic(gram, beta):
    """计算 ``beta^T gram beta``，用于在不暴露原矩阵的前提下求拟合平方和。"""
    size = len(gram)
    parts = (beta[i] * sum(gram[i][j] * beta[j] for j in range(size))
             for i in range(size))
    return fsum_finite(parts)


def fsum_finite(parts):
    """math.fsum 的包装，同时拒绝非有限值。"""
    from math import fsum

    total = fsum(parts)
    if not isfinite(total):
        raise ValueError('non-finite arithmetic result')
    return total


def dot(left, right):
    if len(left) != len(right):
        raise ValueError('vector dimensions differ')
    return fsum_finite(a * b for a, b in zip(left, right))


def norm(values):
    return sqrt(max(0.0, dot(values, values)))
