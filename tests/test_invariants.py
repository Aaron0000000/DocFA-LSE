"""三条不变量的可测形式。"""

import pytest
import torch

from docfa.eval import runner
from docfa.fusion import SlotFusion
from docfa.slot import SlotSealedError

from _helpers import DOC_A, make_manager


def test_fusion_is_identity_at_init():
    fuse = SlotFusion(num_layers=2, d_model=64, pi_dim=8)
    h = torch.randn(1, 3, 64)
    read_out = torch.randn(1, 3, 64)
    pi = torch.randn(8)
    out = fuse(0, h, read_out, pi, 1.0)
    assert torch.equal(out, h)  # 零初始化：训练第 0 步是恒等映射


def test_zero_gate_skips_the_branch():
    fuse = SlotFusion(num_layers=1, d_model=8, pi_dim=4)
    h = torch.randn(1, 2, 8)
    out = fuse(0, h, None, None, 0.0)
    assert out is h  # 直接返回，连矩阵乘都不做


def test_i1_frozen_slot_is_bitwise_absent():
    mgr = make_manager()
    slot = mgr.ingest(DOC_A, doc_id="A")
    q = "2023 年研发费用是多少千元？"

    active = mgr.turn(q, explicit=["A"])
    assert slot.meta.slot_id in active.active_slots
    assert not torch.equal(active.logits, mgr.baseline_logits(q))

    mgr.freeze(slot, "test")
    mgr.reader.reset()
    frozen = mgr.turn("hello world", retrieval_scores={slot.meta.slot_id: (0.0, 1.0)})

    assert mgr.reader.calls == 0, "冻结槽不应触发任何读出"
    assert torch.equal(frozen.logits, mgr.baseline_logits("hello world"))


def test_i2_sealed_slot_rejects_writes():
    mgr = make_manager()
    slot = mgr.ingest(DOC_A, doc_id="A")
    with pytest.raises(SlotSealedError):
        slot.set_kv([])


def test_i2_new_version_creates_new_slot():
    mgr = make_manager()
    old = mgr.ingest(DOC_A, doc_id="A")
    new = mgr.ingest_version("2024 年研发费用为 2,000,000 千元。", old, doc_id="A")
    assert new.meta.slot_id != old.meta.slot_id
    assert new.meta.version == old.meta.version + 1
    assert new.meta.parent_slot_id == old.meta.slot_id
    assert old.state.value == "ARCHIVED"


def test_i3_read_covers_every_token():
    mgr = make_manager()
    slot = mgr.ingest(DOC_A, doc_id="A")
    mgr.turn("研发费用是多少？", explicit=["A"])
    assert mgr.reader.attended[slot.meta.slot_id] == slot.meta.n_tokens


def test_runner_reports_invariants_after_freeze():
    mgr = make_manager()
    slot = mgr.ingest(DOC_A, doc_id="A")
    mgr.turn("研发费用是多少？", explicit=["A"])
    mgr.freeze(slot, "test")
    report = runner.frozen_zero_impact(mgr, "hello world")
    assert report["bitwise_identical"] is True
    assert report["reads_during_frozen_turn"] == 0
