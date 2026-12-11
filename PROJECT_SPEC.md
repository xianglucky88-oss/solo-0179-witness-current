# 核两样本检验与漂移归因

给定两批嵌入，构建核相似度并在授权置换空间复算零分布，返回检验统计量、显著性与差异方向见证。

## 行为契约

两组各至少两个样本，合计至多 512 条。每次置换严格保留各层的参考样本数量。无偏统计可能为负。随机傅里叶结果使用有偏统计口径。

## 计算流程

核统计的独立分量、精确与抽样置换、留一见证和多重检验。

`examples/workflows.py` 提供完整输入、公开入口调用和预期结果。每项演示覆盖正常和失败或预算边界。

## 源码职责

| 模块 | 定义 |
| --- | --- |
| `witnesscurrent/sample.py` | `Sample` |
| `witnesscurrent/cohorts.py` | `Cohorts`、`cohorts` |
| `witnesscurrent/distance.py` | `squared_distance` |
| `witnesscurrent/gaussian.py` | `RBF` |
| `witnesscurrent/linear.py` | `linear` |
| `witnesscurrent/multi_kernel.py` | `kernel_mixture` |
| `witnesscurrent/bandwidth.py` | `median_bandwidth` |
| `witnesscurrent/gram.py` | `Gram`、`gram` |
| `witnesscurrent/split.py` | `split` |
| `witnesscurrent/sums.py` | `within`、`across` |
| `witnesscurrent/mmd.py` | `mmd` |
| `witnesscurrent/blocks.py` | `Stratum`、`strata` |
| `witnesscurrent/cardinality.py` | `assignment_count` |
| `witnesscurrent/exact_null.py` | `assignments` |
| `witnesscurrent/sampled_null.py` | `sampled_assignments` |
| `witnesscurrent/null_plan.py` | `NullPlan`、`plan` |
| `witnesscurrent/tail.py` | `tail_probability` |
| `witnesscurrent/hypothesis.py` | `TestResult`、`permutation_test` |
| `witnesscurrent/witness.py` | `WitnessPoint`、`witness` |
| `witnesscurrent/leave_one.py` | `leave_one` |
| `witnesscurrent/exemplars.py` | `exemplars` |
| `witnesscurrent/separation.py` | `witness_identity` |
| `witnesscurrent/projection.py` | `project` |
| `witnesscurrent/ablation.py` | `ablate_axes` |
| `witnesscurrent/subgroup.py` | `subgroups` |
| `witnesscurrent/multiplicity.py` | `holm` |
| `witnesscurrent/localization.py` | `localize` |
| `witnesscurrent/standardize.py` | `standardize_pooled` |
| `witnesscurrent/sensitivity.py` | `bandwidth_study` |
| `witnesscurrent/random_features.py` | `RandomFeatures`、`random_features` |
| `witnesscurrent/approximate.py` | `approximate_mmd` |
| `witnesscurrent/kernel_sums.py` | 精确核和及密集或增量更新 |
| `witnesscurrent/joint_inference.py` | 多视图零分布校准和 max-statistic 推断 |

| `joint_inference` | `KernelView` 和 `joint_permutation_test` 将预先指定的核视图放进共享置换空间，在联合全局零假设下给出 max-statistic 调整结果。可运行工作流 `python3 -m examples.workflows joint_inference`。拒绝重复视图名，零方差视图不产生虚假显著性。 |

## 去采集条件的剩余相似性对齐

连续标签的训练样本分散在多个采集站。`run_batch` 在一次逻辑训练批内，用调用方给定
带宽的现有高斯核分别计算嵌入侧与标签侧相似度，把左/右样本身份单独效应与 0–16 个
具名冻结对称采集核的任意线性组合作为可解释项，求两侧原相似性中未被最佳平方误差
拟合解释的剩余相似性，并返回其夹角余弦（对齐值）。

所有有效有序样本对（无序对两方向互为回执、数值相同只计一次，含对角项）作为同权
观测；填充不进入对齐或梯度。秩揭示求解按机器精度的相对谱尺度容差剔除零方向与
重复方向，近独立方向仍参与解释，等价的改名、非零尺度变换给出相同结果。任一侧
剩余相似性 RMS 不高于 1e-12，或其范数不超过仅排除身份效应后范数的 1e-8 时报告
无剩余信号。未收齐、证据冲突、无剩余信号分别报告且不返回对齐值与梯度。

协调端只累加 Gram 统计量与交叉乘积，任何一端都不收齐整批原嵌入或任一完整核矩阵；
原嵌入梯度（标签与采集核固定）按有效样本身份交还持有端。改分站或改回包顺序后，
对齐值与各梯度相对同一公开目标的整批结果误差不超过
`1e-6 * max(参考绝对值和, 1)`。

| 模块 | 定义 |
| --- | --- |
| `residual_eigen` | 秩揭示 Jacobi 特征分解、`pseudoinverse_solve`、`solve_batch` |
| `residual_design` | `Layout`、`BatchStats`、`ResidualFit`、`fitted_value` |
| `residual_status` | 批处理状态、`BatchResult`、`GradientDelivery` 与无信号阈值 |
| `residual_federation` | `Receipt`、`CollectionKernel`、`StationInput`、`run_batch` |
