"""去采集条件对齐批处理的状态与结果类型。"""
from dataclasses import dataclass, field

# 处理失败或无信号时使用的状态；这三种状态均不返回对齐值和梯度。
NOT_COLLECTED = 'not_collected'
EVIDENCE_CONFLICT = 'evidence_conflict'
NO_RESIDUAL_SIGNAL = 'no_residual_signal'
ALIGNED = 'aligned'

# 无剩余信号阈值（与题面一致）。
RMS_LIMIT = 1e-12
NORM_RATIO_LIMIT = 1e-8
# 分站结果相对同一公开目标整批结果的允许误差系数。
REPARTITION_TOLERANCE = 1e-6


@dataclass(frozen=True)
class GradientDelivery:
    """按有效样本身份交还持有端的原嵌入梯度。"""

    station: str
    gradients: tuple  # ((sample_id, (gradient_component, ...)), ...)


@dataclass(frozen=True)
class BatchResult:
    """一次逻辑训练批的回执。

    ``status`` 为 :data:`ALIGNED` 时 ``alignment`` 与 ``deliveries`` 有效；
    其余三种状态下二者为 ``None``，由 ``reasons`` 给出全部触发原因。
    ``privacy_ledger`` 记录跨站消息，可用于核验没有任何一端收齐整批原嵌入
    或任一完整核矩阵。
    """

    status: str
    alignment: object = None
    deliveries: tuple = ()
    reasons: tuple = ()
    residual_fit: object = None
    privacy_ledger: tuple = field(default_factory=tuple, compare=False)

    @property
    def ok(self):
        return self.status == ALIGNED
