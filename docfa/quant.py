"""int8 量化的 KV 存储。见设计文档 §3.5 / §6.2。

冻结槽常驻成本 = 3.6GB / 32k 文档（fp16, 28 层 GQA-8），必须量化。
量化会引入重建误差，因此：

  * 每个槽记录 ``enc_recon_err``（相对误差）；
  * 引用置信度随误差衰减（假精确防护，见设计文档 §7 风险表）；
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class Quantized:
    """per-channel 对称 int8 量化结果。"""

    q: torch.Tensor
    scale: torch.Tensor
    dtype: torch.dtype

    def dequantize(self) -> torch.Tensor:
        return self.q.to(self.dtype) * self.scale

    def nbytes(self) -> int:
        return self.q.numel() * self.q.element_size() + self.scale.numel() * self.scale.element_size()


def quantize_int8(x: torch.Tensor, dim: int = -2, eps: float = 1e-8) -> Quantized:
    """按 ``dim`` 逐通道对称量化。

    默认 ``dim=-2``：对 [H_kv, L, dh] 沿 token 维求通道幅度，
    每个 (head, channel) 一个 scale —— 与 KIVI 的 per-channel 思路一致。
    """
    scale = x.detach().abs().amax(dim=dim, keepdim=True).clamp_min(eps) / 127.0
    q = torch.clamp(torch.round(x / scale), -127, 127).to(torch.int8)
    return Quantized(q=q, scale=scale, dtype=x.dtype)


def dequantize(qt: Quantized) -> torch.Tensor:
    return qt.dequantize()


def relative_error(x: torch.Tensor, x_hat: torch.Tensor, eps: float = 1e-8) -> float:
    """‖x - x̂‖ / ‖x‖。用于度量「假精确」风险。"""
    denom = x.float().norm().clamp_min(eps)
    return float((x.float() - x_hat.float()).norm() / denom)


def nbytes(t: torch.Tensor) -> int:
    return t.numel() * t.element_size()
