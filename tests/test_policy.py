"""激活/冻结策略：边距、滞回、成本感知、F5。"""

from docfa.config import GateConfig
from docfa.gate import GateController
from docfa.policy import ActivationPolicy, FreezePolicy, Priority
from docfa.slot import DocumentSlot
from docfa.types import GateSignals, SlotMeta, SlotState, WakeTier


def _slot(pinned: bool = False) -> DocumentSlot:
    meta = SlotMeta(slot_id="s", doc_id="d", content_hash="h", pinned=pinned)
    return DocumentSlot(meta)


def test_activation_needs_margin():
    policy = ActivationPolicy(GateConfig())
    low_margin = policy.decide(GateSignals(retrieval=0.9, margin=0.0), SlotState.DORMANT)
    assert low_margin.action == "skim"

    ok = policy.decide(GateSignals(retrieval=0.9, margin=0.2), SlotState.DORMANT)
    assert ok.action == "activate"
    assert ok.mode.value == "M2"


def test_explicit_reference_forces_activation():
    policy = ActivationPolicy(GateConfig())
    d = policy.decide(GateSignals(retrieval=0.0), SlotState.FROZEN, explicit=True)
    assert d.action == "activate" and d.forced


def test_fidelity_demand_activates_with_weak_retrieval():
    policy = ActivationPolicy(GateConfig())
    d = policy.decide(GateSignals(retrieval=0.45, margin=0.0, gamma=0.9), SlotState.DORMANT)
    assert d.action == "activate"


def test_hysteresis_requires_patience_and_dwell():
    ctrl = GateController(GateConfig(freeze_patience=3, min_dwell_steps=2))
    slot = _slot()
    slot.activate(0)

    actions = [ctrl.observe(slot, 0.05, i) for i in range(1, 4)]
    assert actions[:2] == [None, None]
    assert actions[2] == "freeze"

    # 中间出现高门控会打断连续计数
    slot2 = _slot()
    slot2.activate(0)
    seq = [ctrl.observe(slot2, g, i) for i, g in enumerate([0.05, 0.9, 0.05, 0.05], start=1)]
    assert seq[-1] is None


def test_freeze_threshold_is_cost_aware():
    ctrl = GateController(GateConfig(tau_down=0.2))
    assert ctrl.tau_down_for(WakeTier.R0) > ctrl.tau_down_for(WakeTier.R2)
    assert ctrl.tau_down_for(WakeTier.R2) >= ctrl.tau_down_for(WakeTier.R4)


def test_pinned_slot_never_freezes():
    ctrl = GateController(GateConfig(freeze_patience=1, min_dwell_steps=1))
    slot = _slot(pinned=True)
    slot.activate(0)
    for i in range(5):
        assert ctrl.observe(slot, 0.0, i) is None


def test_f5_answer_closed_freezes_immediately():
    fp = FreezePolicy(GateConfig())
    slot = _slot()
    slot.activate(0)
    assert fp.evaluate(slot, step=1, answer_closed=True) == ("freeze", "F5 answer closed with citation")


def test_f6_superseded_archives():
    fp = FreezePolicy(GateConfig())
    slot = _slot()
    slot.activate(0)
    action, reason = fp.evaluate(slot, step=1, superseded=True)
    assert action == "archive" and reason.startswith("F6")


def test_priority_prefers_pinned_and_recent():
    p = Priority()
    pinned, plain = _slot(pinned=True), _slot()
    assert p.score(pinned, step=5) > p.score(plain, step=5)
