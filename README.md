# solo-0179-witness-current

核两样本检验与漂移归因。给定两批嵌入，构建核相似度并在授权置换空间复算零分布，返回检验统计量、显著性与差异方向见证。

## 运行

使用 Python 3.11.2，依赖 Python 标准库。在仓库根目录运行：

```sh
python3 --version
python3 -m compileall -q witnesscurrent examples
python3 -m examples.workflows all
```

也可在精确版本的容器里运行：

```sh
docker run --rm --network none -v "$PWD:/work:ro" -w /work docker.m.daocloud.io/library/python:3.11.2-slim-bullseye python -m examples.workflows all
```

通过 `import witnesscurrent` 使用库。公开入口为 `ablate_axes`、`approximate_mmd`、`median_bandwidth`、`cohorts`、`exemplars`、`RBF`、`gram`、`permutation_test`、`linear`、`localize`、`mmd`、`kernel_mixture`、`random_features`、`Sample`、`bandwidth_study`、`witness_identity`、`standardize_pooled`、`witness`、`run_batch`、`StationInput`、`CollectionKernel`、`Receipt`、`BatchResult`、`GradientDelivery`。

## 去采集条件的剩余相似性对齐

`run_batch` 在一次逻辑训练批内返回去除采集条件后的两侧剩余相似性对齐值，并把该值对
原嵌入的梯度按有效样本身份交还持有端。两侧相似度复用现有高斯核 `RBF`，带宽由调用方
分别给定；可解释项为左/右样本身份的单独效应与 0–16 个具名冻结对称采集核的任意线性
组合。协调端只聚合 Gram 统计量，任何一端都不收齐整批原嵌入或任一完整核矩阵。未收齐、
证据冲突、无剩余信号分别报告，均不返回对齐值与梯度。性质测试见
`python3 -m tests.test_residual_alignment`。

`KernelView` 和 `joint_permutation_test` 将预先指定的核视图放进共享置换空间，在联合全局零假设下给出 max-statistic 调整结果。

| 演示 | 场景 | 正常行为 | 边界行为 |
| --- | --- | --- | --- |
| `statistic` | 分解嵌入总体差异 | 线性有偏差异为 2.25，低样本无偏估计可以为负 | 重复下标被拒绝 |
| `exact` | 枚举可交换分层零分布 | 两个 2/4 层恰好产生 36 个标记分配 | 过大的强制精确枚举被预算拒绝 |
| `sampled` | 抽样分层零分布 | 固定种子和预算产生相同尾部概率与零分布 | 超限重复次数被拒绝 |
| `witness` | 查询两侧核均值与差异 | 线性见证在查询点得 -3，总体差异满足经验见证恒等式 | 维度错误被拒绝 |
| `exemplars` | 定位留一高贡献样本 | 返回两条不同的样本证据，绝对见证大小降序 | 无效条数被拒绝 |
| `localize` | 校正可估计分层的显著性 | 东部有证据，单侧新层显示不可估计 | 非法 p 值被拒绝 |
| `ablate` | 按坐标扰动比较差异 | 删除第一维使线性差异统计量变化更大 | 单维输入无法再消融 |
| `standardize` | 统一尺度并保留分层 | 池化中心归零且块键顺序保留 | 重名样本被拒绝 |
| `sensitivity` | 比较多尺度核统计 | 同比例带宽扫描保留相同零分布规模，混合核归一化 | 全零混合权重被拒绝 |
| `approximate` | 用随机傅里叶映射近似差异 | 固定映射可复现，近似值与精确 RBF 有偏估计相差小于 0.06 | 不匹配的映射维度被拒绝 |
| `joint_inference` | 共享分层置换的多核联合推断 | 在同一分层置换空间计算尺度校准的联合及逐视图结果 | 拒绝重复视图名，零方差视图不产生虚假显著性 |
| `residual_alignment` | 去采集条件的剩余相似性对齐 | 对齐值匹配集中式 oracle，解析梯度通过有限差分校验 | 非法带宽被拒绝 |
| `residual_repartition` | 改分站与改回包顺序 | 对齐与各梯度相对整批目标满足 1e-6 容差 | 状态在重划下保持一致 |
| `residual_equivalence` | 等价采集条件表达 | 零方向、重复方向、改名、非零尺度变换均不改变结果 | 重名核被拒绝 |
| `residual_near_independent` | 极接近但独立的两条件 | 两方向都被识别为独立并参与解释 | 数值秩按机器精度容差判定 |
| `residual_not_collected` | 回执未收齐 | 报告 `not_collected`，不返回对齐值与梯度 | 缺对角回执同样未收齐 |
| `residual_conflict` | 证据冲突 | 双向回执不一致报 `evidence_conflict` | 嵌入标签证据不符被拒绝 |
| `residual_no_signal` | 无剩余信号 | 残差 RMS 不高于 1e-12 时报 `no_residual_signal` | 不返回对齐值与梯度 |
| `residual_privacy` | 隐私边界 | 跨站消息仅含逐对标量与差向量 | 台账不含整批嵌入或完整核矩阵 |

运行单项时把 `all` 换为表中的演示名。输入约束及模块职责见 [PROJECT_SPEC.md](PROJECT_SPEC.md)。
