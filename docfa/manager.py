"""主控：把槽、门控、读出、融合、冻结串成一次 turn。见设计文档 §3.5 / §5.1。

一次 turn 的执行顺序（与设计文档 §五 的时序一致）：

  1. 计算信号（检索 / 语义 / 保真 / 近期需求）
  2. L0 规则决策：激活 / 探测 / 保持
  3. 预算裁剪（超额则按优先级降级）
  4. 门控：逐槽逐层 g
  5. 前向：每层做一次「query -> 槽 KV」的稠密读出并门控注入（g=0 整支跳过）
  6. 引用收集（degraded 槽被过滤，I3）
  7. 冻结判定（F1 门控滞回 / F5 答案闭环 / F2 漂移 / F3 预算）
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch

from .config import ManagerConfig
from .fusion import SlotFusion
from .gate import GateController, GateFn, signals_batch
from .policy import ActivationPolicy, FreezePolicy, Priority
from .reader import SlotReader
from .salience import char_mask, token_mask
from .slot import DocumentSlot, content_hash, new_slot_id
from .store import DocStore
from .trace import Tracer
from .types import Decision, GateSignals, ReadMode, SlotMeta, SlotState, TurnResult

_DEMAND_WORDS = (
    "多少", "几", "具体", "原文", "引用", "第几条", "数字", "金额",
    "比例", "日期", "表格", "精确", "逐字",
)


class SlotManager:
    def __init__(
        self,
        backend,
        cfg: Optional[ManagerConfig] = None,
        gate_fn: Optional[GateFn] = None,
        fusion: Optional[SlotFusion] = None,
        reader: Optional[SlotReader] = None,
        store: Optional[DocStore] = None,
        tracer: Optional[Tracer] = None,
    ) -> None:
        self.backend = backend
        self.cfg = cfg or ManagerConfig()
        self.device = getattr(backend, "device", torch.device("cpu"))
        self.store = store or DocStore()
        self.tracer = tracer or Tracer()

        self.ctrl = GateController(self.cfg.gate)
        self.act_policy = ActivationPolicy(self.cfg.gate)
        self.freeze_policy = FreezePolicy(self.cfg.gate)
        self.priority = Priority()

        self.gate_fn = (gate_fn or GateFn(backend.num_layers)).to(self.device)
        self.fusion = (fusion or SlotFusion(backend.num_layers, backend.d_model, self.cfg.pi_dim)).to(
            self.device
        )
        cos, sin = backend.rope_cache()
        self.reader = reader or SlotReader(cos, sin)

        self.step_idx = 0
        self._forced: Dict[str, bool] = {}

    # ==================================================================
    # 文档入库
    # ==================================================================
    def ingest(
        self,
        text: str,
        doc_id: Optional[str] = None,
        trust_level: float = 0.5,
        pinned: bool = False,
        source_uri: str = "",
    ) -> DocumentSlot:
        h = content_hash(text)
        existing = self.store.by_hash(h)
        if existing is not None:
            self.store.acquire(existing.meta.slot_id)
            self.tracer.emit(self.step_idx, "dedupe", existing.meta.slot_id, content_hash=h)
            return existing

        ids = self.backend.tokenize(text)
        if len(ids) > self.cfg.slot.max_doc_tokens:
            ids = ids[: self.cfg.slot.max_doc_tokens]

        kv = self.backend.encode_document(ids)
        pi = self.backend.doc_pi(ids)
        offsets = self.backend.token_offsets(text)[: len(ids)]
        flags = token_mask(offsets, char_mask(text))

        meta = SlotMeta(
            slot_id=new_slot_id(),
            doc_id=doc_id or h[:10],
            content_hash=h,
            n_tokens=len(ids),
            trust_level=trust_level,
            pinned=pinned,
            source_uri=source_uri,
            created_step=self.step_idx,
        )
        slot = DocumentSlot(
            meta=meta, kv=kv, pi=pi, token_ids=ids, text=text, salience=flags
        )
        slot.seal()  # I2：编码完成即写保护
        slot.state = SlotState.DORMANT

        self.store.put(slot)
        self.tracer.emit(
            self.step_idx,
            "ingest",
            slot.meta.slot_id,
            doc_id=meta.doc_id,
            n_tokens=meta.n_tokens,
            kv_MB=round(slot.kv_nbytes() / 1024**2, 3),
        )
        return slot

    def ingest_version(self, text: str, prev: DocumentSlot, **kw) -> DocumentSlot:
        """文档更新：生成新版本槽，旧槽归档（F6）。"""
        kw.pop("doc_id", None)
        new = self.ingest(text, doc_id=prev.meta.doc_id, **kw)
        new.meta.version = prev.meta.version + 1
        new.meta.parent_slot_id = prev.meta.slot_id
        prev.archive()
        self.tracer.emit(
            self.step_idx, "archive", prev.meta.slot_id, reason="F6 superseded", by=new.meta.slot_id
        )
        return new

    # ==================================================================
    # 一次 turn
    # ==================================================================
    def turn(
        self,
        text: str,
        retrieval_scores: Optional[Dict[str, object]] = None,
        explicit: Sequence[str] = (),
        pending_question: bool = False,
        answer_closed: bool = False,
    ) -> TurnResult:
        self.step_idx += 1
        ids = self.backend.tokenize(text)
        q_vec = self.backend.embed(ids).mean(dim=1)[0].detach()

        decisions: List[Tuple[str, Decision]] = []
        signals_map: Dict[str, GateSignals] = {}
        self._forced = {}

        for slot in self.store.all():
            if slot.state is SlotState.ARCHIVED:
                continue
            sig = self._signals(slot, q_vec, text, retrieval_scores)
            signals_map[slot.meta.slot_id] = sig
            is_explicit = slot.meta.doc_id in explicit or slot.meta.slot_id in explicit
            dec = self.act_policy.decide(sig, slot.state, explicit=is_explicit, pinned=slot.meta.pinned)
            decisions.append((slot.meta.slot_id, dec))
            if dec.forced:
                self._forced[slot.meta.slot_id] = True
            self._apply_decision(slot, dec)

        self._enforce_budget()

        active = [s for s in self.store.all() if s.state is SlotState.ACTIVE]
        gates = self._gates(active, signals_map) if active else {}

        logits = self._forward(ids, active, gates)

        citations = self.reader.citations(self.cfg.citation_prob_threshold)
        citations = [
            c for c in citations if not (self.store.get(c.slot_id) and self.store.get(c.slot_id).degraded)
        ]

        frozen: List[str] = []
        for slot in active:
            sid = slot.meta.slot_id
            g_mean = float(gates[sid].mean()) if sid in gates else 0.0
            slot.stats.read_count += 1
            slot.stats.citation_count += sum(1 for c in citations if c.slot_id == sid)

            action = self.ctrl.observe(slot, g_mean, self.step_idx, pending=pending_question)
            fp = self.freeze_policy.evaluate(
                slot,
                self.step_idx,
                answer_closed=answer_closed,
                budget_pressure=False,
                pending=pending_question,
            )
            reason = None
            if fp is not None and fp[0] in ("freeze", "archive"):
                reason = fp[1]
            elif action == "freeze":
                reason = "F1 low gate streak"
            if reason is not None:
                self.freeze(slot, reason=reason)
                frozen.append(sid)

        for c in citations:
            self.tracer.emit(self.step_idx, "cite", c.slot_id, doc_pos=c.doc_pos, prob=round(c.prob, 4))

        return TurnResult(
            logits=logits,
            citations=citations,
            active_slots=[s.meta.slot_id for s in active],
            frozen_slots=frozen,
            gated_out=[s.meta.slot_id for s in active if s.meta.slot_id in gates and float(gates[s.meta.slot_id].mean()) == 0.0],
            decisions=decisions,
            gates={sid: [round(float(x), 4) for x in g] for sid, g in gates.items()},
        )

    # ==================================================================
    # 基线：完全不带任何槽的前向（I1 的对照）
    # ==================================================================
    def baseline_logits(self, text: str) -> torch.Tensor:
        ids = self.backend.tokenize(text)
        return self.backend.forward_ids(ids)[0]

    # ==================================================================
    # 冻结 / 唤醒
    # ==================================================================
    def freeze(self, slot: DocumentSlot, reason: str = "") -> float:
        err = slot.freeze(self.step_idx, quantize=self.cfg.slot.quantize_on_freeze)
        self.tracer.emit(
            self.step_idx,
            "freeze",
            slot.meta.slot_id,
            reason=reason,
            recon_err=round(err, 5),
            tier=slot.wake_tier.value,
            kv_MB=round(slot.kv_nbytes() / 1024**2, 3),
        )
        if err > self.cfg.recon_err_budget:
            self.tracer.emit(
                self.step_idx, "degrade", slot.meta.slot_id, recon_err=round(err, 5),
                note="citation confidence degraded (false-precision guard)",
            )
        return err

    def thaw(self, slot: DocumentSlot) -> None:
        slot.thaw(self.step_idx)
        self.tracer.emit(self.step_idx, "thaw", slot.meta.slot_id, tier=slot.wake_tier.value)

    def archive(self, slot: DocumentSlot, reason: str = "") -> None:
        slot.archive()
        self.tracer.emit(self.step_idx, "archive", slot.meta.slot_id, reason=reason)

    # ==================================================================
    # 内部
    # ==================================================================
    def _signals(
        self,
        slot: DocumentSlot,
        q_vec: torch.Tensor,
        text: str,
        retrieval_scores: Optional[Dict[str, object]],
    ) -> GateSignals:
        score, margin = 0.0, 1.0
        provided = False
        if retrieval_scores:
            raw = retrieval_scores.get(slot.meta.doc_id)
            if raw is None:
                raw = retrieval_scores.get(slot.meta.slot_id)
            if raw is not None:
                provided = True
                if isinstance(raw, (tuple, list)):
                    score, margin = float(raw[0]), float(raw[1])
                else:
                    score, margin = float(raw), 1.0
        if not provided and slot.pi is not None:
            # 没有外部检索分时，用 query 与 pi_s 的余弦作为检索代理
            score = self._cos(q_vec, slot.pi)

        gamma = 1.0 if any(w in text for w in _DEMAND_WORDS) else 0.0
        return GateSignals(
            retrieval=score,
            margin=margin,
            alpha=score,
            gamma=gamma,
            beta=slot.stats.attn_mass_ema,
            pinned=float(slot.meta.pinned),
        )

    @staticmethod
    def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
        a = a.float().flatten()
        b = b.float().flatten()
        if a.numel() != b.numel():
            n = min(a.numel(), b.numel())
            a, b = a[:n], b[:n]
        denom = a.norm().clamp_min(1e-8) * b.norm().clamp_min(1e-8)
        return float((a @ b) / denom)

    def _apply_decision(self, slot: DocumentSlot, dec: Decision) -> None:
        sid = slot.meta.slot_id
        if dec.action == "activate":
            if slot.state is SlotState.FROZEN:
                self.thaw(slot)
            elif slot.state is not SlotState.ACTIVE:
                slot.activate(self.step_idx)
            self.tracer.emit(
                self.step_idx, "activate", sid, mode=dec.mode.value,
                reason=dec.reason, forced=dec.forced, tier=slot.wake_tier.value,
            )
        elif dec.action == "skim":
            slot.skim()
            self.tracer.emit(self.step_idx, "skim", sid, reason=dec.reason)

    def _gates(
        self,
        active: List[DocumentSlot],
        signals_map: Dict[str, GateSignals],
    ) -> Dict[str, torch.Tensor]:
        order = [s.meta.slot_id for s in active]
        sig = signals_batch(signals_map, order).to(self.device)
        with torch.no_grad():
            g = self.gate_fn(sig)  # [N, L]
        for i, sid in enumerate(order):
            if self._forced.get(sid) or self.store.get(sid).meta.pinned:
                g[i] = 1.0  # 显式引用 / pin：强制满门控
        return {sid: g[i] for i, sid in enumerate(order)}

    def _enforce_budget(self) -> None:
        budget = self.cfg.budget
        active = [s for s in self.store.all() if s.state is SlotState.ACTIVE]
        if (
            len(active) <= budget.max_active_slots
            and sum(s.meta.n_tokens for s in active) <= budget.max_active_tokens
        ):
            return
        scored = sorted(
            active,
            key=lambda s: self.priority.score(s, self.step_idx, retrieval=s.stats.gate_ema),
            reverse=True,
        )
        keep: List[DocumentSlot] = []
        tokens = 0
        for s in scored:
            if len(keep) < budget.max_active_slots and tokens + s.meta.n_tokens <= budget.max_active_tokens:
                keep.append(s)
                tokens += s.meta.n_tokens
            else:
                self.freeze(s, reason="F3 budget pressure")

    def _forward(
        self,
        ids: List[int],
        active: List[DocumentSlot],
        gates: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        self.reader.clear_citations()

        if not active:
            return self.backend.forward_ids(ids)[0]

        def hook(layer: int, h: torch.Tensor) -> torch.Tensor:
            q = self.backend.project_q(layer, h)
            for slot in active:
                g = float(gates[slot.meta.slot_id][layer])
                if g == 0.0:  # I1
                    continue
                out = self.reader.read_layer(layer, q, slot)
                h = self.fusion(layer, h, out, slot.pi, g)
            return h

        logits, _ = self.backend.forward_ids(ids, slot_hook=hook)
        return logits

    # ==================================================================
    def report(self) -> Dict[str, object]:
        return {
            "step": self.step_idx,
            "slots": [s.report() for s in self.store.all()],
            "memory": self.store.memory_report(),
            "trace": self.tracer.summary(),
        }
