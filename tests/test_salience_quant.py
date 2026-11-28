"""细节 span 检测与 KV 量化。"""

import torch

from docfa.quant import quantize_int8, relative_error
from docfa.salience import char_mask, detect_spans, keep_indices, token_mask


def test_detects_numbers_dates_quotes_and_clauses():
    text = "2023 年 12 月，研发费用 1,284,530 千元，同比增长 12%。见第 3 条，引文“务必逐字”。"
    kinds = {s.kind for s in detect_spans(text)}
    assert "number" in kinds
    assert "date" in kinds
    assert "clause" in kinds
    assert "quote" in kinds


def test_number_span_covers_exact_digits():
    text = "研发费用 1,284,530 千元"
    spans = [s for s in detect_spans(text) if s.kind == "number"]
    assert spans
    assert "1,284,530" in text[spans[0].start : spans[0].end]


def test_char_mask_and_token_mask():
    text = "abc 1,234 def"
    flags = char_mask(text)
    assert any(flags)
    offsets = [(i, i + 1) for i in range(len(text))]
    tmask = token_mask(offsets, flags)
    assert len(tmask) == len(text)
    assert tmask[4] is True


def test_keep_indices_always_keeps_salience_tokens():
    flags = [False] * 10
    flags[3] = True
    idx = keep_indices(flags, keep_ratio=0.5)
    assert 3 in idx
    assert len(idx) < 10


def test_int8_roundtrip_error_is_small():
    torch.manual_seed(0)
    x = torch.randn(4, 64, 16)
    q = quantize_int8(x)
    assert q.q.dtype == torch.int8
    assert relative_error(x, q.dequantize()) < 0.02


def test_quantization_is_per_channel():
    x = torch.zeros(2, 32, 8)
    x[0] = 1.0
    x[1] = 100.0
    q = quantize_int8(x)
    assert not torch.allclose(q.scale[0], q.scale[1])
