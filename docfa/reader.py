"""读出：query -> 文档 KV 的稠密交叉注意力。见设计文档 §3.2。

这是「精确性契约（I3）」的实现点：

  * 累加跑遍该槽 **全部** n_doc 个 token；
  * softmax 分母只含该槽的 token，不与对话/其他槽竞争；
  * 逐槽独立归一化（per-slot softmax），多槽之间不共享分母。

位置重基准（§3.4）：K 在编码时已按文档内部位置旋转并缓存，
读出时只把 Q 旋转到槽的锚点上（Q 短、K 长，这是全部收益的来源）。
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence

import torch

from .rope import apply_rope
from .types import Citation


def _broadcast_kv(k: torch.Tensor, v: torch.Tensor, n_q_heads: int):
    """GQA：把 KV 头复制到 Q 头数。"""
    n_kv = k.shape[1]
    if n_q_heads == n_kv:
        return k, v
    if n_q_heads % n_kv != 0:
        raise ValueError(f"n_q_heads={n_q_heads} not divisible by n_kv_heads={n_kv}")
    rep = n_q_heads // n_kv
    return k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)


def dense_cross_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_bias: Optional[torch.Tensor] = None,
    causal: bool = False,
):
    """q: [B,Hq,Lq,dh]；k,v: [B,Hkv,Lk,dh] -> (out [B,Hq,Lq,dh], probs [B,Hq,Lq,Lk])。"""
    k, v = _broadcast_kv(k, v, q.shape[1])
    logits = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(q.shape[-1])
    if attn_bias is not None:
        logits = logits + attn_bias
    if causal:
        lq, lk = q.shape[-2], k.shape[-2]
        mask = torch.ones(lq, lk, device=q.device, dtype=torch.bool).triu(diagonal=lk - lq + 1)
        logits = logits.masked_fill(mask, torch.finfo(logits.dtype).min)
    probs = torch.softmax(logits.float(), dim=-1).to(q.dtype)
    out = torch.matmul(probs, v)
    return out, probs


class SlotReader:
    """逐层、逐槽的读出器。

    ``attended`` 记录每个槽实际参与 softmax 的 token 数 ——
    这是 I3 的可测形式：必须等于槽的 ``meta.n_tokens``。
    """

    def __init__(self, cos: torch.Tensor, sin: torch.Tensor) -> None:
        self.cos = cos
        self.sin = sin
        self.attended: Dict[str, int] = {}
        self.calls = 0
        self._cites: List[Citation] = []
        self.last_probs: Dict[str, torch.Tensor] = {}

    # ------------------------------------------------------------------
    def _rotate_q(self, q: torch.Tensor, anchor: int) -> torch.Tensor:
        if self.cos.device != q.device:
            self.cos = self.cos.to(q.device)
            self.sin = self.sin.to(q.device)
        lq = q.shape[-2]
        pos = torch.arange(anchor, anchor + lq, device=q.device)
        cos = self.cos[pos].to(q.dtype).unsqueeze(0).unsqueeze(1)  # [1,1,Lq,dh]
        sin = self.sin[pos].to(q.dtype).unsqueeze(0).unsqueeze(1)
        return apply_rope(q, cos, sin)

    def read_layer(
        self,
        layer: int,
        q: torch.Tensor,
        slot,
        anchor: Optional[int] = None,
        record_citations: bool = True,
        record: bool = True,
    ) -> torch.Tensor:
        """返回 [B, Lq, Hq*dh]，可直接送进 SlotFusion。"""
        k, v = slot.layers()[layer]
        k = k.unsqueeze(0)
        v = v.unsqueeze(0)

        n_doc = k.shape[2]
        anchor = n_doc if anchor is None else anchor
        q_rot = self._rotate_q(q, anchor)

        out, probs = dense_cross_attention(q_rot, k, v)

        if record:
            self.calls += 1
            self.attended[slot.meta.slot_id] = n_doc
            self.last_probs[slot.meta.slot_id] = probs
        if record_citations:
            self._collect_citations(slot, probs)

        b, h, lq, dh = out.shape
        return out.transpose(1, 2).reshape(b, lq, h * dh)

    # ------------------------------------------------------------------
    # 消融 B6：把多槽拼成一个长 KV、共享一次 softmax（错误做法，仅用于对照）
    # ------------------------------------------------------------------
    def read_concat(self, layer: int, q: torch.Tensor, slots: Sequence) -> torch.Tensor:
        ks, vs = [], []
        for slot in slots:
            k, v = slot.layers()[layer]
            ks.append(k)
            vs.append(v)
        k = torch.cat(ks, dim=1).unsqueeze(0)
        v = torch.cat(vs, dim=1).unsqueeze(0)
        anchor = k.shape[2]
        q_rot = self._rotate_q(q, anchor)
        out, _ = dense_cross_attention(q_rot, k, v)
        b, h, lq, dh = out.shape
        return out.transpose(1, 2).reshape(b, lq, h * dh)

    # ------------------------------------------------------------------
    def _collect_citations(self, slot, probs: torch.Tensor) -> None:
        pm = probs.mean(dim=1)[0]  # [Lq, Lk]
        vals, idx = pm.max(dim=-1)
        for i in range(pm.shape[0]):
            self._cites.append(
                Citation(
                    slot_id=slot.meta.slot_id,
                    query_pos=i,
                    doc_pos=int(idx[i].item()),
                    prob=float(vals[i].item()),
                )
            )

    def citations(self, threshold: float = 0.2) -> List[Citation]:
        return [c for c in self._cites if c.prob >= threshold]

    def clear_citations(self) -> None:
        self._cites.clear()

    def reset(self) -> None:
        self.attended.clear()
        self.last_probs.clear()
        self.calls = 0
        self._cites.clear()
