"""门控：逐层标量门 + 滞回控制器。见设计文档 §3.2 / §3.3。

为什么是 sigmoid 而不是 softmax：
    证据是**叠加**的，不是互斥的。softmax 路由强制 Σg=1（开一个就关另一个），
    而同时读两篇文档完全合法。逐槽独立 sigmoid 才能表达"两篇都开"。

为什么门控逐层：
    浅层需要词法级细节（数字串、表格单元格），深层需要语义级概括。
    一个开关管所有层，会让"精确"与"理解"互相牵制。
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
from torch import nn

from .config import GateConfig
from .types import GateSignals, SlotState, WakeTier


class GateFn(nn.Module):
    """$g_s^{(l)} = \\sigma(f_\\theta(\\text{signals}))_l$。

    初始化偏置为 -2.0 ⇒ 初始门控 ≈ 0.12，偏保守（宁可不读，也不乱读）。
    恒等性由 ``SlotFusion`` 的零初始化保证，不依赖门控恰好为 0。
    """

    NUM_FEATURES = 6

    def __init__(self, num_layers: int, hidden: int = 32, init_bias: float = -2.0) -> None:
        super().__init__()
        self.num_layers = num_layers
        self.net = nn.Sequential(
            nn.Linear(self.NUM_FEATURES, hidden),
            nn.GELU(),
            nn.Linear(hidden, num_layers),
        )
        with torch.no_grad():
            self.net[-1].weight.mul_(0.1)
            self.net[-1].bias.fill_(init_bias)

    def forward(self, signals: torch.Tensor) -> torch.Tensor:
        """signals: [N, 6] -> g: [N, num_layers]。"""
        if signals.numel() == 0:
            return signals.new_zeros((0, self.num_layers))
        return torch.sigmoid(self.net(signals))


class GateController:
    """滞回 + 成本感知的冻结/激活判定（F1 判据的执行者）。"""

    def __init__(self, cfg: GateConfig) -> None:
        self.cfg = cfg

    # 成本感知：唤醒越便宜，越敢冻结（阈值越高，越容易跌破）
    def tau_down_for(self, tier: WakeTier) -> float:
        factor = self.cfg.dwell_cost_factor.get(tier.value, 1.0)
        return min(self.cfg.tau_down * factor, self.cfg.tau_up * 0.95)

    def observe(
        self,
        slot,
        g_mean: float,
        step: int,
        pending: bool = False,
    ) -> Optional[str]:
        """返回 "activate" / "freeze" / None，并同步更新槽统计。"""
        st = slot.stats
        st.gate_ema = 0.9 * st.gate_ema + 0.1 * g_mean
        st.attn_mass_ema = st.gate_ema

        if slot.state is SlotState.ACTIVE:
            st.dwell_steps += 1
            if g_mean < self.tau_down_for(slot.wake_tier):
                st.low_gate_streak += 1
            else:
                st.low_gate_streak = 0

            ready = (
                st.low_gate_streak >= self.cfg.freeze_patience
                and st.dwell_steps >= self.cfg.min_dwell_steps
                and not slot.meta.pinned
                and not pending
            )
            return "freeze" if ready else None

        if slot.state in (SlotState.DORMANT, SlotState.FROZEN, SlotState.SKIM):
            if g_mean >= self.cfg.tau_up:
                return "activate"
        return None


def signals_batch(signals: Dict[str, GateSignals], order) -> torch.Tensor:
    rows = [signals[sid].as_row() for sid in order]
    return torch.tensor(rows, dtype=torch.float32)
