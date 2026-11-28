"""端到端：两篇文档的隔离、冻结、唤醒、预算、降级。"""

from docfa.types import SlotState, WakeTier

from _helpers import DOC_A, DOC_B, make_manager


def _scores(*slots):
    return {s.meta.slot_id: (0.0, 1.0) for s in slots}


def test_two_docs_are_isolated_and_a_freezes_on_answer_close():
    mgr = make_manager()
    a = mgr.ingest(DOC_A, doc_id="A")
    b = mgr.ingest(DOC_B, doc_id="B")

    res = mgr.turn(
        "2023 年研发费用是多少？",
        explicit=["A"],
        retrieval_scores=_scores(a, b),
        answer_closed=True,
    )
    assert res.active_slots == [a.meta.slot_id]
    assert res.frozen_slots == [a.meta.slot_id]
    assert a.state is SlotState.FROZEN
    assert b.state is SlotState.DORMANT

    res2 = mgr.turn("2022 年销售费用？", explicit=["B"], retrieval_scores=_scores(a, b))
    assert res2.active_slots == [b.meta.slot_id]
    assert a.state is SlotState.FROZEN, "B 的读取不应唤醒 A"


def test_thaw_brings_slot_back_to_active():
    mgr = make_manager()
    a = mgr.ingest(DOC_A, doc_id="A")
    mgr.turn("研发费用是多少？", explicit=["A"], retrieval_scores=_scores(a), answer_closed=True)
    assert a.state is SlotState.FROZEN

    mgr.turn("再看一下 A", explicit=["A"], retrieval_scores=_scores(a))
    assert a.state is SlotState.ACTIVE
    assert a.wake_tier is WakeTier.R0  # 已反量化常驻


def test_thaw_resets_idle_clock_so_f2_does_not_refreeze():
    """回归：唤醒后必须刷新 last_active_step，否则会被 F2 立刻冻结。"""
    mgr = make_manager()
    a = mgr.ingest(DOC_A, doc_id="A")
    mgr.turn("研发费用是多少？", explicit=["A"], retrieval_scores=_scores(a), answer_closed=True)
    assert a.state is SlotState.FROZEN

    for _ in range(4):  # 让 step 前进，制造"闲置很多轮"的假象
        mgr.turn("无关对话", retrieval_scores=_scores(a))

    res = mgr.turn("再看一下 A", explicit=["A"], retrieval_scores=_scores(a))
    assert a.meta.slot_id in res.active_slots
    assert a.state is SlotState.ACTIVE, "唤醒后不应在同一个 turn 里被 F2 又冻结"


def test_citations_point_to_the_source_slot():
    mgr = make_manager()
    a = mgr.ingest(DOC_A, doc_id="A")
    res = mgr.turn("研发费用是多少？", explicit=["A"])
    assert res.citations
    assert all(c.slot_id == a.meta.slot_id for c in res.citations)
    assert all(0 <= c.doc_pos < a.meta.n_tokens for c in res.citations)


def test_degraded_slot_cannot_supply_citations():
    mgr = make_manager()
    slot = mgr.ingest(DOC_A, doc_id="A")
    slot.compact(keep_ratio=0.5)  # 有损压缩 -> M1.5
    res = mgr.turn("研发费用是多少？", explicit=["A"])
    assert res.citations == []


def test_budget_downgrades_extra_slots():
    mgr = make_manager()
    a = mgr.ingest(DOC_A, doc_id="A")
    b = mgr.ingest(DOC_B, doc_id="B")
    mgr.cfg.budget.max_active_slots = 1

    mgr.turn("2023 年研发费用是多少？", explicit=["A", "B"], retrieval_scores=_scores(a, b))
    active = [s for s in (a, b) if s.state is SlotState.ACTIVE]
    assert len(active) == 1


def test_report_and_trace():
    mgr = make_manager()
    mgr.ingest(DOC_A, doc_id="A")
    mgr.turn("研发费用是多少？", explicit=["A"])
    rep = mgr.report()
    assert rep["memory"]["num_slots"] == 1
    assert rep["trace"]["ingest"] == 1
    assert rep["trace"]["activate"] >= 1
