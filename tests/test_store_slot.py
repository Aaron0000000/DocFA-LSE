"""槽与仓库：去重、引用计数、冻结量化、有损压缩降级。"""

from docfa.slot import SlotSealedError
from docfa.types import SlotState, WakeTier

from _helpers import DOC_A, make_manager


def test_dedupe_by_content_hash():
    mgr = make_manager()
    a1 = mgr.ingest(DOC_A, doc_id="A")
    a2 = mgr.ingest(DOC_A, doc_id="A")
    assert a1.meta.slot_id == a2.meta.slot_id
    assert mgr.store.refcount(a1.meta.slot_id) == 2


def test_freeze_quantizes_shrinks_and_switches_tier():
    mgr = make_manager()
    slot = mgr.ingest(DOC_A, doc_id="A")
    before = slot.kv_nbytes()

    err = mgr.freeze(slot, "test")

    assert slot.state is SlotState.FROZEN
    assert slot.quantized
    assert slot.wake_tier is WakeTier.R1
    assert slot.kv is None            # 已迁出
    assert err < 0.05
    assert slot.kv_nbytes() < before  # int8 更小
    assert len(slot.layers()) == 2    # 唤醒时按需反量化


def test_thaw_returns_to_active():
    mgr = make_manager()
    slot = mgr.ingest(DOC_A, doc_id="A")
    mgr.freeze(slot, "test")
    slot.thaw()
    assert slot.state is SlotState.ACTIVE
    assert slot.layers()  # 反量化可用


def test_compact_marks_degraded_and_reduces_tokens():
    mgr = make_manager()
    slot = mgr.ingest(DOC_A, doc_id="A")
    before = slot.meta.n_tokens

    ratio = slot.compact(keep_ratio=0.4)

    assert slot.degraded and slot.compacted
    assert slot.meta.n_tokens < before
    assert 0 < ratio <= 1.0


def test_memory_report_tracks_states():
    mgr = make_manager()
    mgr.ingest(DOC_A, doc_id="A")
    mgr.ingest("另一份文档：2021 年管理费用 100 千元。", doc_id="B")
    report = mgr.store.memory_report()
    assert report["num_slots"] == 2
    assert report["kv_MB"] > 0
    assert "DORMANT" in report["by_state"]


def test_store_release_decrements_refcount():
    mgr = make_manager()
    slot = mgr.ingest(DOC_A, doc_id="A")
    mgr.ingest(DOC_A, doc_id="A")
    assert mgr.store.release(slot.meta.slot_id) == 1
