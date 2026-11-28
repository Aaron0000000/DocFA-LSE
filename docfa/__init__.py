"""DocFA —— 文档级可激活 / 可冻结 Full Attention 槽（MVP-A 参考实现）。

设计文档见 README.md。核心不变量：

    I1 零影响恒等 : 槽冻结时，主路径输出与「该文档从未存在」逐位等价
    I2 状态不可变 : 文档 KV 按 content_hash 写一次，任何 token 不得再写入
    I3 精确性契约 : M2 读必须对该文档全部 token 做稠密 softmax，禁止 top-k
"""

from .types import GateSignals, ReadMode, SlotMeta, SlotState, SlotStats, WakeTier
from .config import BudgetConfig, GateConfig, ManagerConfig, SlotConfig
from .slot import DocumentSlot
from .store import DocStore
from .gate import GateController, GateFn
from .reader import SlotReader, dense_cross_attention
from .fusion import SlotFusion
from .manager import SlotManager, TurnResult
from .trace import Tracer

__all__ = [
    "GateSignals",
    "ReadMode",
    "SlotMeta",
    "SlotState",
    "SlotStats",
    "WakeTier",
    "SlotConfig",
    "GateConfig",
    "BudgetConfig",
    "ManagerConfig",
    "DocumentSlot",
    "DocStore",
    "GateController",
    "GateFn",
    "SlotReader",
    "dense_cross_attention",
    "SlotFusion",
    "SlotManager",
    "TurnResult",
    "Tracer",
]

__version__ = "0.1.0"
