"""RoPE 与位置重基准。见设计文档 §3.4。

关键约定（实现层面的修正）：

  * 文档 K 在**编码时**就已按「文档内部位置 0..n-1」旋转并存进缓存；
  * 读出时**只旋转 Q**，把 Q 的位置放在文档末尾之后的虚拟锚点上。

数学依据：RoPE 的注意力 logit 只依赖相对位移，

    (R_m q)·(R_n k) = q^T R_{n-m} k

所以把整篇文档「搬」到 query 前面，等价于把 query 的绝对位置搬到
文档末尾附近：n_doc 个 K 不用动，只有 L_q（通常 1~几十）个 Q 需要旋转。
这就是「旋转 Q 不旋转 K」能成立的原因。
"""

from __future__ import annotations

import torch


def build_rope_cache(
    head_dim: int,
    max_pos: int,
    base: float = 10000.0,
    device=None,
    dtype: torch.dtype = torch.float32,
):
    """构造 cos/sin 表，形状均为 [max_pos, head_dim]（GPT-NeoX 约定）。"""
    if head_dim % 2 != 0:
        raise ValueError(f"head_dim must be even, got {head_dim}")
    inv_freq = 1.0 / (
        base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim)
    )
    pos = torch.arange(max_pos, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)          # [max_pos, head_dim/2]
    emb = torch.cat([freqs, freqs], dim=-1)     # [max_pos, head_dim]
    return emb.cos().to(dtype), emb.sin().to(dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1] // 2
    return torch.cat([-x[..., d:], x[..., :d]], dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: [..., L, d]，cos/sin: [L, d] 或可广播到 [..., L, d]。"""
    return x * cos + rotate_half(x) * sin


def rope_at(cos: torch.Tensor, sin: torch.Tensor, positions: torch.Tensor):
    """按位置索引 cos/sin。

    positions: [L] -> 返回 [L, d]
    positions: [B, L] -> 返回 [B, L, d]
    """
    return cos[positions], sin[positions]


def effective_anchor(n_doc: int, gap: int = 1) -> int:
    """槽的位置锚点：让最后一个文档 token 与第一个 query token 相距 gap。

    文档位置是 0..n_doc-1，query 从 anchor 开始。
    """
    return n_doc - 1 + gap
