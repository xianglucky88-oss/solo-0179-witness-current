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

通过 `import witnesscurrent` 使用库。公开入口为 `ablate_axes`、`approximate_mmd`、`median_bandwidth`、`cohorts`、`exemplars`、`RBF`、`gram`、`permutation_test`、`linear`、`localize`、`mmd`、`kernel_mixture`、`random_features`、`Sample`、`bandwidth_study`、`witness_identity`、`standardize_pooled`、`witness`。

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

运行单项时把 `all` 换为表中的演示名。输入约束及模块职责见 [PROJECT_SPEC.md](PROJECT_SPEC.md)。
