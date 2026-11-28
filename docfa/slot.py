"""文档注意力槽（Document Attention Slot）。见设计文档 §2。

一个槽 = 一份不可变的 KV 记忆 + 一组元数据 + 一个生命周期状态。

三条不变量在类型层面的落点：

  I1 —— ``state`` 为 FROZEN 时，manager 不会把它放进 active 集合，
        read 分支根本不发射（不是"算完乘 0"）。
  I2 —— ``seal()`` 之后 ``set_kv`` 抛 ``SlotSealedError``；内容的任何变更
        必须走新版本槽（``version`` +  ``parent_slot_id``）。
  I3 —— ``degraded`` 为 True（做过有损压缩）时，manager 不允许它产出引用。
"""

from __future__ import annotations

import hashlib
import uuid
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from . import quant as qt
from .types import SlotMeta, SlotState, SlotStats, WakeTier


class SlotSealedError(RuntimeError):
    """I2 违反：试图写入一个已封存的槽。"""


def content_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def new_slot_id() -> str:
    return "slot_" + uuid.uuid4().hex[:12]


class DocumentSlot:
    """一份文档的全精度记忆。

    ``kv`` 为 ``List[(K, V)]``，每层一对，形状 ``[n_kv_heads, n_tokens, head_dim]``，
    且 K 已按**文档内部位置**旋转（见 rope.py 的说明）。
    """

    def __init__(
        self,
        meta: SlotMeta,
        kv: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        summary_kv: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        pi: Optional[torch.Tensor] = None,
        token_ids: Optional[Sequence[int]] = None,
        text: str = "",
        salience: Optional[Sequence[bool]] = None,
    ) -> None:
        self.meta = meta
        self.stats = SlotStats()
        self.state = SlotState.DORMANT
        self.kv = list(kv) if kv is not None else None
        self.summary_kv = summary_kv
        self.pi = pi
        self.token_ids = list(token_ids or [])
        self.text = text
        self.salience = list(salience) if salience is not None else None
        self.wake_tier = WakeTier.R0 if kv is not None else WakeTier.R2

        self.degraded = False          # 做过有损压缩 -> 不可作为引用来源（I3）
        self.compacted = False
        self._sealed = False
        self._kv_q: Optional[List[Tuple[qt.Quantized, qt.Quantized]]] = None
        self._kind = "doc"

    # ------------------------------------------------------------------
    # I2：封存与写保护
    # ------------------------------------------------------------------
    def seal(self) -> "DocumentSlot":
        self._sealed = True
        return self

    @property
    def sealed(self) -> bool:
        return self._sealed

    def set_kv(self, kv: List[Tuple[torch.Tensor, torch.Tensor]]) -> None:
        if self._sealed:
            raise SlotSealedError(
                f"slot {self.meta.slot_id} is sealed; document KV is write-once (I2). "
                "Create a new-version slot instead."
            )
        self.kv = list(kv)

    # ------------------------------------------------------------------
    # 读取 KV（冻结后按需反量化 = R1 -> R0 的搬运）
    # ------------------------------------------------------------------
    def layers(self) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        if self.kv is not None:
            return self.kv
        if self._kv_q is not None:
            self.kv = [(k.dequantize(), v.dequantize()) for k, v in self._kv_q]
            self.wake_tier = WakeTier.R0
            return self.kv
        raise RuntimeError(f"slot {self.meta.slot_id} has no KV (needs re-encode, tier R2)")

    def has_kv(self) -> bool:
        return self.kv is not None or self._kv_q is not None

    @property
    def quantized(self) -> bool:
        return self._kv_q is not None

    # ------------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------------
    def activate(self, step: int) -> "DocumentSlot":
        if self.state is SlotState.ARCHIVED:
            raise RuntimeError("archived slot cannot be activated directly")
        self.state = SlotState.ACTIVE
        self.stats.last_active_step = step
        self.stats.dwell_steps = 0
        self.stats.low_gate_streak = 0
        return self

    def skim(self) -> "DocumentSlot":
        if self.state is not SlotState.ACTIVE:
            self.state = SlotState.SKIM
        return self

    def freeze(self, step: int, quantize: bool = True) -> float:
        """冻结：量化 + 迁出 + 写保护。返回量化重建相对误差。

        注意：冻结**不删除** ``token_ids``，所以最坏情况可以走 R2 重编码。
        """
        err = 0.0
        if quantize and self.kv is not None and self._kv_q is None:
            quantized = []
            errs: List[float] = []
            for k, v in self.kv:
                qk = qt.quantize_int8(k)
                qv = qt.quantize_int8(v)
                quantized.append((qk, qv))
                errs.append(qt.relative_error(k, qk.dequantize()))
                errs.append(qt.relative_error(v, qv.dequantize()))
            self._kv_q = quantized
            self.kv = None  # 模拟迁出显存
            err = max(errs) if errs else 0.0

        self.state = SlotState.FROZEN
        self.stats.frozen_at_step = step
        self.stats.enc_recon_err = max(self.stats.enc_recon_err, err)
        self.wake_tier = WakeTier.R1 if self._kv_q is not None else WakeTier.R2
        return err

    def thaw(self, step: int = -1) -> "DocumentSlot":
        """R0/R1 唤醒：只改状态位；KV 按需反量化在 ``layers()`` 里完成。

        必须同步刷新 ``last_active_step``：否则一个刚被唤醒的槽会立刻
        看起来"闲置了很多轮"，被 F2（主题漂移）错误冻结。
        """
        if self.state is SlotState.ARCHIVED:
            raise RuntimeError("archived slot cannot be thawed")
        self.state = SlotState.ACTIVE
        self.stats.low_gate_streak = 0
        self.stats.dwell_steps = 0
        if step >= 0:
            self.stats.last_active_step = step
        return self

    def archive(self) -> "DocumentSlot":
        self.state = SlotState.ARCHIVED
        return self

    # ------------------------------------------------------------------
    # 有损压缩（可选、显式、会降级引用资格）
    # ------------------------------------------------------------------
    def compact(self, keep_ratio: float = 0.25, indices: Optional[Sequence[int]] = None) -> float:
        """按 salience 保留细节 token，其余按比例保留。

        一旦压缩，``degraded=True``，该槽不得再作为引用来源（M1.5）。
        返回保留比例。
        """
        from .salience import keep_indices

        if self.salience is None:
            raise RuntimeError("compact() needs a salience mask")

        if indices is None:
            indices = keep_indices(self.salience, keep_ratio=keep_ratio)
        idx = torch.tensor(list(indices), dtype=torch.long)
        src = self.layers()
        new_kv: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for k, v in src:
            # k, v: [n_kv_heads, n_tokens, head_dim] -> 沿 token 维（dim=1）切片
            new_kv.append((k.index_select(1, idx).contiguous(), v.index_select(1, idx).contiguous()))
        self.kv = new_kv
        self._kv_q = None
        self.salience = [bool(self.salience[i]) for i in indices]
        self.degraded = True
        self.compacted = True
        self.meta.n_tokens = len(indices)
        self.stats.compression_ratio = len(indices) / max(1, len(self.token_ids))
        return self.stats.compression_ratio

    # ------------------------------------------------------------------
    # 成本
    # ------------------------------------------------------------------
    def kv_nbytes(self) -> int:
        if self.kv is not None:
            return sum(qt.nbytes(k) + qt.nbytes(v) for k, v in self.kv)
        if self._kv_q is not None:
            total = 0
            for k, v in self._kv_q:
                total += k.nbytes() + v.nbytes()
            return total
        return 0

    def pi_nbytes(self) -> int:
        return qt.nbytes(self.pi) if self.pi is not None else 0

    def report(self) -> Dict[str, object]:
        return {
            "slot_id": self.meta.slot_id,
            "doc_id": self.meta.doc_id,
            "state": self.state.value,
            "wake_tier": self.wake_tier.value,
            "n_tokens": self.meta.n_tokens,
            "kv_MB": round(self.kv_nbytes() / 1024**2, 3),
            "quantized": self.quantized,
            "degraded": self.degraded,
            "recon_err": round(self.stats.enc_recon_err, 5),
            "reads": self.stats.read_count,
            "citations": self.stats.citation_count,
            "version": self.meta.version,
            "trust": self.meta.trust_level,
            "pinned": self.meta.pinned,
        }
