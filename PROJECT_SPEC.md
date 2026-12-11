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
| `witnesscurrent/random_features.py` | `RandomFeatures`、`StableRandomFeatures`、`random_features`、`random_feature_similarity` |
| `witnesscurrent/approximate.py` | `approximate_mmd` |
| `witnesscurrent/authorization.py` | 分站授权采样、`SupplyStation`、`AuthorizationService`、`PrefixEvidenceRegistry`、前缀区间与冲突证据 |
| `witnesscurrent/kernel_sums.py` | 精确核和及密集或增量更新 |
| `witnesscurrent/joint_inference.py` | 多视图零分布校准和 max-statistic 推断 |

### 共享分层置换的多核联合推断

`KernelView` 和 `joint_permutation_test` 将预先指定的核视图放进共享置换空间，在联合全局零假设下给出 max-statistic 调整结果。

可运行工作流 `python3 -m examples.workflows joint_inference`。拒绝重复视图名，零方差视图不产生虚假显著性。
