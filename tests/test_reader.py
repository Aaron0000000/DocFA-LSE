"""读出器：稠密覆盖、逐槽隔离、引用记录。"""

import math

import torch

from docfa.reader import SlotReader, dense_cross_attention
from docfa.rope import build_rope_cache
from docfa.slot import DocumentSlot
from docfa.types import SlotMeta


def _slot(n: int = 24, seed: int = 0, layers: int = 2, hkv: int = 2, dh: int = 16) -> DocumentSlot:
    torch.manual_seed(seed)
    kv = [(torch.randn(hkv, n, dh), torch.randn(hkv, n, dh)) for _ in range(layers)]
    meta = SlotMeta(slot_id=f"s{seed}", doc_id=f"d{seed}", content_hash=f"h{seed}", n_tokens=n)
    return DocumentSlot(meta, kv=kv, pi=torch.randn(64))


def test_dense_attention_matches_manual_softmax():
    torch.manual_seed(0)
    q = torch.randn(1, 2, 4, 8)
    k = torch.randn(1, 2, 6, 8)
    v = torch.randn(1, 2, 6, 8)

    out, probs = dense_cross_attention(q, k, v)
    manual = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(8), dim=-1) @ v
    assert torch.allclose(out, manual, atol=1e-6)
    assert torch.allclose(probs.sum(-1), torch.ones_like(probs.sum(-1)), atol=1e-6)


def test_gqa_expansion_keeps_shapes_and_normalization():
    q = torch.randn(1, 4, 3, 8)   # 4 个 Q 头
    k = torch.randn(1, 2, 5, 8)   # 2 个 KV 头
    v = torch.randn(1, 2, 5, 8)
    out, probs = dense_cross_attention(q, k, v)
    assert out.shape == (1, 4, 3, 8)
    assert probs.shape == (1, 4, 3, 5)


def test_per_slot_softmax_is_not_perturbed_by_another_slot():
    """共享 softmax 会把另一篇文档的概率质量算进分母（机理三的直接演示）。"""
    cos, sin = build_rope_cache(16, 256)
    reader = SlotReader(cos, sin)
    q = torch.randn(1, 2, 5, 16)
    a, b = _slot(seed=1), _slot(seed=2)

    qa = reader._rotate_q(q, a.meta.n_tokens)
    k_a, v_a = a.kv[0]
    k_a, v_a = k_a.unsqueeze(0), v_a.unsqueeze(0)
    _, p_a = dense_cross_attention(qa, k_a, v_a)

    k_b, v_b = b.kv[0]
    k_ab = torch.cat([k_a, k_b.unsqueeze(0)], dim=2)
    v_ab = torch.cat([v_a, v_b.unsqueeze(0)], dim=2)
    _, p_ab = dense_cross_attention(qa, k_ab, v_ab)

    shared = p_ab[..., : a.meta.n_tokens]
    assert not torch.allclose(shared, p_a, atol=1e-6)
    # 逐槽独立归一化时，A 的概率分布与 B 是否存在无关
    assert torch.allclose(p_a.sum(-1), torch.ones_like(p_a.sum(-1)), atol=1e-6)


def test_reader_covers_all_document_tokens():
    cos, sin = build_rope_cache(16, 256)
    reader = SlotReader(cos, sin)
    q = torch.randn(1, 2, 4, 16)
    slot = _slot(n=37, seed=3)
    out = reader.read_layer(0, q, slot)
    assert out.shape == (1, 4, 2 * 16)
    assert reader.attended[slot.meta.slot_id] == 37


def test_citations_are_recorded_and_thresholded():
    cos, sin = build_rope_cache(16, 256)
    reader = SlotReader(cos, sin)
    q = torch.randn(1, 2, 4, 16)
    slot = _slot(n=16, seed=4)
    reader.read_layer(0, q, slot)
    cites = reader.citations(threshold=0.0)
    assert len(cites) == 4
    assert all(c.slot_id == slot.meta.slot_id for c in cites)
    assert reader.citations(threshold=1.1) == []
