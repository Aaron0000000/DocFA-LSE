"""文档槽仓库：去重、引用计数、分块 KV 缓存、显存/内存核算。

见设计文档 §5.3（去重与共享）与 §6.2（存储策略）。

设计要点：
  * ``put`` 按 ``content_hash`` 去重 —— 同一篇文档被重复检索只编码一次；
  * ``acquire/release`` 做引用计数 —— 多轮对话、多请求共享同一份 KV；
  * ``chunk`` 级缓存 —— 文档更新时只重算变更的 chunk（R3 唤醒）。
"""

from __future__ import annotations

from typing import Dict, List, Optional

import torch

from .slot import DocumentSlot


class DocStore:
    def __init__(self) -> None:
        self._slots: Dict[str, DocumentSlot] = {}
        self._by_hash: Dict[str, str] = {}
        self._refcount: Dict[str, int] = {}
        self._chunks: Dict[str, List[tuple]] = {}

    # ------------------------------------------------------------------
    # 槽
    # ------------------------------------------------------------------
    def put(self, slot: DocumentSlot) -> DocumentSlot:
        """按 content_hash 去重；命中则返回已有槽并 +1 引用。"""
        h = slot.meta.content_hash
        if h in self._by_hash:
            existing_id = self._by_hash[h]
            self._refcount[existing_id] += 1
            return self._slots[existing_id]

        self._slots[slot.meta.slot_id] = slot
        self._by_hash[h] = slot.meta.slot_id
        self._refcount[slot.meta.slot_id] = 1
        return slot

    def get(self, slot_id: str) -> Optional[DocumentSlot]:
        return self._slots.get(slot_id)

    def by_hash(self, h: str) -> Optional[DocumentSlot]:
        sid = self._by_hash.get(h)
        return self._slots.get(sid) if sid else None

    def acquire(self, slot_id: str) -> DocumentSlot:
        slot = self._slots[slot_id]
        self._refcount[slot_id] = self._refcount.get(slot_id, 0) + 1
        return slot

    def release(self, slot_id: str) -> int:
        self._refcount[slot_id] = max(0, self._refcount.get(slot_id, 0) - 1)
        return self._refcount[slot_id]

    def refcount(self, slot_id: str) -> int:
        return self._refcount.get(slot_id, 0)

    def all(self) -> List[DocumentSlot]:
        return list(self._slots.values())

    # ------------------------------------------------------------------
    # 分块 KV 缓存（R3：文档版本变更时只重算变更块）
    # ------------------------------------------------------------------
    def put_chunk(self, chunk_hash: str, kv: List[tuple]) -> None:
        self._chunks[chunk_hash] = kv

    def get_chunk(self, chunk_hash: str) -> Optional[List[tuple]]:
        return self._chunks.get(chunk_hash)

    def has_chunk(self, chunk_hash: str) -> bool:
        return chunk_hash in self._chunks

    # ------------------------------------------------------------------
    # 核算
    # ------------------------------------------------------------------
    def memory_report(self) -> Dict[str, object]:
        by_state: Dict[str, Dict[str, float]] = {}
        total_kv = 0
        total_pi = 0
        for slot in self._slots.values():
            st = slot.state.value
            row = by_state.setdefault(st, {"slots": 0, "kv_MB": 0.0, "tokens": 0})
            row["slots"] += 1
            row["kv_MB"] = round(row["kv_MB"] + slot.kv_nbytes() / 1024**2, 3)
            row["tokens"] += slot.meta.n_tokens
            total_kv += slot.kv_nbytes()
            total_pi += slot.pi_nbytes()
        return {
            "num_slots": len(self._slots),
            "num_chunks_cached": len(self._chunks),
            "kv_MB": round(total_kv / 1024**2, 3),
            "pi_MB": round(total_pi / 1024**2, 4),
            "by_state": by_state,
        }

    def active_tokens(self) -> int:
        return sum(s.meta.n_tokens for s in self._slots.values() if s.state.value == "ACTIVE")
