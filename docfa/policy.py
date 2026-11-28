"""激活 / 冻结策略。见设计文档 §3.2 / §3.3 / §5.1。

这里是 **L0 规则层**：
  * 显式引用与 pin 拥有最高优先级，直接强制激活（forced=True，绕过门控）；
  * 检索激活必须同时满足「绝对分」与「边距」——避免"每篇都像"时误激活；
  * 低于激活阈值但高于探测阈值时，降级为 M1 廉价探测，而不是直接全量读。
"""

from __future__ import annotations

from typing import Optional, Tuple

from .config import GateConfig
from .types import Decision, GateSignals, ReadMode, SlotState


class ActivationPolicy:
    def __init__(self, cfg: GateConfig) -> None:
        self.cfg = cfg

    def decide(
        self,
        signals: GateSignals,
        state: SlotState,
        explicit: bool = False,
        pinned: bool = False,
    ) -> Decision:
        if state is SlotState.ARCHIVED:
            return Decision("hold", ReadMode.M0, "archived")

        if explicit:
            return Decision("activate", ReadMode.M2, "explicit reference", forced=True)

        if pinned and signals.retrieval >= 0.2:
            return Decision("activate", ReadMode.M2, "pinned", forced=True)

        # T2：检索命中，且与第二名的边距足够大
        if (
            signals.retrieval >= self.cfg.retrieval_threshold
            and signals.margin >= self.cfg.retrieval_margin
        ):
            return Decision("activate", ReadMode.M2, f"retrieval={signals.retrieval:.2f}")

        # T3：保真需求（数值/日期/引文类问题）
        if (
            signals.gamma >= 0.7
            and signals.retrieval >= 0.7 * self.cfg.retrieval_threshold
        ):
            return Decision("activate", ReadMode.M2, "fidelity demand")

        # M1 探测：相关但不确信
        if signals.retrieval >= self.cfg.probe_threshold:
            return Decision("skim", ReadMode.M1, "probe")

        return Decision("hold", ReadMode.M0, "below threshold")


class FreezePolicy:
    """F2 / F3 / F5 / F6 的判定（F1 的门控滞回在 GateController 里）。"""

    def __init__(self, cfg: GateConfig) -> None:
        self.cfg = cfg

    def evaluate(
        self,
        slot,
        step: int,
        answer_closed: bool = False,
        superseded: bool = False,
        budget_pressure: bool = False,
        pending: bool = False,
    ) -> Optional[Tuple[str, str]]:
        if superseded:
            return "archive", "F6 superseded by newer version"
        if slot.meta.pinned:
            return None
        # F5：答案闭环且有引用 —— 最干净的冻结信号
        if answer_closed:
            return "freeze", "F5 answer closed with citation"
        # F3：预算压力
        if budget_pressure:
            return "freeze", "F3 budget pressure"
        # F2：主题漂移（长时间未被读且注意力质量低）
        idle = step - slot.stats.last_active_step if slot.stats.last_active_step >= 0 else 0
        if (
            slot.state is SlotState.ACTIVE
            and slot.stats.attn_mass_ema < self.cfg.drift_threshold
            and idle >= self.cfg.freeze_patience
        ):
            return "freeze", "F2 topic drift"
        if pending:
            return None
        return None


class Priority:
    """多槽超额时的降级/驱逐优先级。见设计文档 §5.1。

    p = w1*retrieval + w2*recency + w3*usage + w4*pin + w5*gamma - w6*conflict - w7*cost
    """

    def __init__(
        self,
        w_retrieval: float = 1.0,
        w_recency: float = 0.5,
        w_usage: float = 0.3,
        w_pin: float = 2.0,
        w_gamma: float = 0.6,
        w_conflict: float = 0.8,
        w_cost: float = 0.2,
    ) -> None:
        self.w = dict(
            retrieval=w_retrieval,
            recency=w_recency,
            usage=w_usage,
            pin=w_pin,
            gamma=w_gamma,
            conflict=w_conflict,
            cost=w_cost,
        )

    def score(
        self,
        slot,
        step: int,
        retrieval: float = 0.0,
        gamma: float = 0.0,
        conflict: float = 0.0,
    ) -> float:
        last = slot.stats.last_active_step
        idle = max(0, step - last) if last >= 0 else step
        recency = 1.0 / (1.0 + idle)
        usage = min(1.0, slot.stats.citation_count / 5.0)
        cost = min(1.0, slot.meta.n_tokens / 32768.0)
        return (
            self.w["retrieval"] * retrieval
            + self.w["recency"] * recency
            + self.w["usage"] * usage
            + self.w["pin"] * float(slot.meta.pinned)
            + self.w["gamma"] * gamma
            - self.w["conflict"] * conflict
            - self.w["cost"] * cost
        )
