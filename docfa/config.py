"""配置。所有阈值集中在这里，便于扫参与消融。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict


@dataclass
class SlotConfig:
    """槽的存储与压缩策略。"""

    max_doc_tokens: int = 32768
    summary_tokens: int = 16
    kv_dtype: str = "fp16"            # 编码期 KV dtype
    quantize_on_freeze: bool = True   # 冻结时转 int8，降低常驻成本
    keep_salience_tokens: bool = True  # 冻结压缩时强制保留数字/表格/引文 span


@dataclass
class GateConfig:
    """激活 / 冻结阈值。见设计文档 §3.2 / §3.3。"""

    tau_up: float = 0.50             # 激活阈值
    tau_down: float = 0.20           # 冻结阈值（非对称，防抖）
    min_dwell_steps: int = 2         # 最小驻留
    freeze_patience: int = 3         # 连续低门控步数 k
    retrieval_threshold: float = 0.55
    retrieval_margin: float = 0.05   # 第一与第二名的边距
    probe_threshold: float = 0.35    # 低于激活但高于它 => M1 探测

    # 冻结阈值随唤醒代价自适应：越便宜越敢冻结。见 §3.6。
    dwell_cost_factor: Dict[str, float] = field(
        default_factory=lambda: {"R0": 1.50, "R1": 1.25, "R2": 1.00, "R3": 0.80, "R4": 0.60}
    )
    drift_threshold: float = 0.25    # F2 主题漂移


@dataclass
class BudgetConfig:
    """多槽资源约束。见设计文档 §5.1。"""

    max_active_slots: int = 2
    max_active_tokens: int = 65536
    evict_only_at_turn_boundary: bool = True


@dataclass
class ManagerConfig:
    slot: SlotConfig = field(default_factory=SlotConfig)
    gate: GateConfig = field(default_factory=GateConfig)
    budget: BudgetConfig = field(default_factory=BudgetConfig)

    citation_prob_threshold: float = 0.20  # 低于它不产出引用
    pi_dim: int = 64
    # 冻结时若量化误差高于此值，引用置信度降级（假精确防护）
    recon_err_budget: float = 2e-2
