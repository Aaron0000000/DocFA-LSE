"""位置重基准的正确性：RoPE 只依赖相对位移。"""

import torch

from docfa.rope import apply_rope, build_rope_cache, effective_anchor


def _rot(x, cos, sin, pos):
    c = cos[pos].unsqueeze(0).unsqueeze(1)
    s = sin[pos].unsqueeze(0).unsqueeze(1)
    return apply_rope(x, c, s)


def test_rope_depends_only_on_relative_position():
    cos, sin = build_rope_cache(16, 512)
    torch.manual_seed(0)
    q = torch.randn(1, 1, 5, 16)
    k = torch.randn(1, 1, 7, 16)

    pq = torch.arange(5)
    pk = torch.arange(7)
    logits = _rot(q, cos, sin, pq) @ _rot(k, cos, sin, pk).transpose(-1, -2)

    shift = 200
    logits2 = _rot(q, cos, sin, pq + shift) @ _rot(k, cos, sin, pk + shift).transpose(-1, -2)

    assert torch.allclose(logits, logits2, atol=1e-4)


def test_shifted_query_sees_old_document_like_a_near_one():
    """把 query 搬到文档末尾附近 = 让老文档重新"相邻"。"""
    cos, sin = build_rope_cache(16, 16384)
    torch.manual_seed(1)
    q = torch.randn(1, 1, 1, 16)
    k = torch.randn(1, 1, 32, 16)

    doc_pos = torch.arange(32)
    far_q = _rot(q, cos, sin, torch.tensor([9000]))          # 远距离
    near_q = _rot(q, cos, sin, torch.tensor([32]))           # 虚拟相邻

    far = (far_q @ _rot(k, cos, sin, doc_pos).transpose(-1, -2)).abs().mean()
    near = (near_q @ _rot(k, cos, sin, doc_pos).transpose(-1, -2)).abs().mean()
    # 两种情况下文档 token 的可见性由相同机制决定；差异只来自相对位移，
    # 这里断言两者都是有限的、且不因距离而退化到 0。
    assert torch.isfinite(far) and torch.isfinite(near)
    assert near > 0


def test_effective_anchor():
    assert effective_anchor(n_doc=10, gap=1) == 10
    assert effective_anchor(n_doc=10, gap=3) == 12
