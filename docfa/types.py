"""基础类型：槽状态、精度档位、唤醒档位、统计与门控信号。

对应设计文档 §2.1（槽状态字段）、§3.1（信号）、§1.3（精度阶梯）、§3.6（唤醒档）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple


class SlotState(str, Enum):
    """槽的生命周期状态。见设计文档 §2.4 状态机。"""

    DORMANT = "DORMANT"   # 只有指针 + 路由键，0 KV，0 计算
    SKIM = "SKIM"         # 只读摘要 token（M1 探测）
    ACTIVE = "ACTIVE"     # 门控打开，参与逐层读出
    FROZEN = "FROZEN"     # 只读、写保护、分支不发射（I1）
    ARCHIVED = "ARCHIVED"  # 被新版本取代 / 明确不再需要


class ReadMode(str, Enum):
    """精度阶梯。见设计文档 §1.3。M2 是唯一可作为引用依据的档位。"""

    M0 = "M0"  # 不读
    M1 = "M1"  # 摘要探测，O(Lq * m)
    M2 = "M2"  # 稠密全量读，O(Lq * n_doc) —— 精确性契约 I3
    M3 = "M3"  # M2 + 二次核验


class WakeTier(str, Enum):
    """唤醒代价档位。冻结阈值随它自适应。见设计文档 §3.6。"""

    R0 = "R0"  # KV 常驻显存
    R1 = "R1"  # KV 在 pinned host
    R2 = "R2"  # 只有 token，需要重编码
    R3 = "R3"  # 版本 diff 增量重编码
    R4 = "R4"  # 全丢弃，需要重新检索


@dataclass
class SlotMeta:
    """槽的身份与元数据（不可变部分）。见设计文档 §2.1 身份/指针/完整性三行。"""

    slot_id: str
    doc_id: str
    content_hash: str
    version: int = 1
    source_uri: str = ""
    n_tokens: int = 0
    trust_level: float = 0.5
    pinned: bool = False
    span_index: List[Tuple[str, int, int]] = field(default_factory=list)
    parent_slot_id: Optional[str] = None
    created_step: int = 0
    doc_emb: Optional[object] = None  # 路由向量（torch.Tensor，[d]），由 backend 提供


@dataclass
class SlotStats:
    """槽的运行时统计（可变部分）。冻结判据 F1/F2 依赖它。"""

    read_count: int = 0
    citation_count: int = 0
    last_active_step: int = -1
    frozen_at_step: int = -1
    attn_mass_ema: float = 0.0
    gate_ema: float = 0.0
    low_gate_streak: int = 0
    dwell_steps: int = 0
    enc_recon_err: float = 0.0     # 量化重建相对误差（假精确的度量）
    compression_ratio: float = 1.0  # 冻结压缩后保留比例


@dataclass
class GateSignals:
    """门控输入信号。见设计文档 §3.3。

    retrieval : 混合检索分（已校准到 [0,1]）
    margin    : 检索第一与第二的差距，防「每篇都像」时误激活
    alpha     : 语义相关（query 与 pi_s 的余弦）
    gamma     : 保真需求（数值/日期/引文类问题的需求强度）
    beta      : 近期需求 EMA
    pinned    : 用户/系统钉住
    """

    retrieval: float = 0.0
    margin: float = 0.0
    alpha: float = 0.0
    gamma: float = 0.0
    beta: float = 0.0
    pinned: float = 0.0

    FEATURE_NAMES: Tuple[str, ...] = ("retrieval", "margin", "alpha", "gamma", "beta", "pinned")

    def as_row(self) -> List[float]:
        return [self.retrieval, self.margin, self.alpha, self.gamma, self.beta, self.pinned]


@dataclass
class Decision:
    """一次激活决策的结果。"""

    action: str          # activate | skim | freeze | hold | archive
    mode: ReadMode
    reason: str
    forced: bool = False  # 显式引用 / pin => 绕过门控


@dataclass
class Citation:
    """一条可回溯的引用。见设计文档 §3.8。"""

    slot_id: str
    query_pos: int
    doc_pos: int
    prob: float


@dataclass
class TurnResult:
    """一次 turn 的完整结果。"""

    logits: object                      # torch.Tensor [B, L, V]
    citations: List[Citation] = field(default_factory=list)
    active_slots: List[str] = field(default_factory=list)
    frozen_slots: List[str] = field(default_factory=list)
    gated_out: List[str] = field(default_factory=list)
    decisions: List[Tuple[str, Decision]] = field(default_factory=list)
    gates: Dict[str, List[float]] = field(default_factory=dict)
