"""门控融合：把读出向量按门控注入主路径。见设计文档 §3.3 / §6.3。

  h' = h + g * W_O [ o_s ‖ π_s ]

两个关键性质：

1. **零初始化**：``W_O`` 初始化为 0，所以训练第 0 步模块是恒等映射，
   嫁接在预训练模型上不会破坏基座（ControlNet 零卷积同一原理）。
2. **g=0 严格跳过**：门控为 0 时直接返回 h，连矩阵乘都不做 ——
   这是 I1「零影响恒等」在实现层面的保证，也是"冻结省算力"的物理基础。
"""

from __future__ import annotations

from typing import Optional

import torch
from torch import nn


class SlotFusion(nn.Module):
    def __init__(self, num_layers: int, d_model: int, pi_dim: int = 64) -> None:
        super().__init__()
        self.num_layers = num_layers
        self.d_model = d_model
        self.pi_dim = pi_dim
        self.proj = nn.ModuleList(
            [nn.Linear(d_model + pi_dim, d_model, bias=False) for _ in range(num_layers)]
        )
        self.zero_init()

    def zero_init(self) -> None:
        with torch.no_grad():
            for p in self.proj:
                p.weight.zero_()

    def is_identity(self) -> bool:
        return all(float(p.weight.abs().sum()) == 0.0 for p in self.proj)

    def forward(
        self,
        layer: int,
        h: torch.Tensor,
        read_out: torch.Tensor,
        pi: Optional[torch.Tensor],
        g,
    ) -> torch.Tensor:
        """h: [B,L,d]；read_out: [B,L,d]；pi: [pi_dim]；g: 标量。"""
        if float(g) == 0.0:  # I1：分支不发射
            return h

        b, l, _ = h.shape
        if pi is None:
            pi = h.new_zeros(self.pi_dim)
        pi = pi.to(device=h.device, dtype=h.dtype).reshape(1, 1, -1).expand(b, l, -1)

        z = torch.cat([read_out, pi], dim=-1)
        return h + g * self.proj[layer](z)
