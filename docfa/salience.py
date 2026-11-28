"""细节 span 检测（salience）。见设计文档 §1.3 机理三与 §3.5 冻结压缩。

为什么不能用「历史注意力」决定保留哪些 token：
    表格里的一个数字在被问到之前注意力分数极低，用它做压缩判据，
    恰好会在需要它的那一步之前被淘汰（因果错配）。
    所以保留决策必须基于**内容类型**：数字、日期、引文、条款、表格行。

这里给出可解释的规则版实现；生产环境应替换为「正则 + 学习分类器」双通道。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class Span:
    kind: str
    start: int
    end: int

    @property
    def length(self) -> int:
        return self.end - self.start


# 顺序即优先级：先匹配的类别在同长度下优先保留其 kind
_PATTERNS: List[Tuple[str, "re.Pattern[str]"]] = [
    ("date", re.compile(r"\d{4}\s*[-/年]\s*\d{1,2}(?:\s*[-/月]\s*\d{1,2})?\s*日?")),
    ("clause", re.compile(r"第\s*[一二三四五六七八九十百零〇\d]+\s*[条章节款项]")),
    (
        "number",
        re.compile(
            r"[-+−]?\d[\d,]*(?:\.\d+)?\s*(?:%|‰|万元|亿元|千元|万|亿|元|美元|CNY|USD)?"
        ),
    ),
    ("quote", re.compile(r"[\"“「『][^\"”」』\n]{1,160}[\"”」』]")),
]

_TABLE_LINE = re.compile(r"(?m)^.*\|.*$")


def detect_spans(text: str) -> List[Span]:
    """返回按位置排序、互不重叠的细节 span。"""
    raw: List[Span] = []
    for kind, pat in _PATTERNS:
        for m in pat.finditer(text):
            if m.end() > m.start():
                raw.append(Span(kind, m.start(), m.end()))
    for m in _TABLE_LINE.finditer(text):
        raw.append(Span("table", m.start(), m.end()))

    raw.sort(key=lambda s: (s.start, -s.length))
    merged: List[Span] = []
    for s in raw:
        if merged and s.start < merged[-1].end:  # 重叠 -> 合并，保留先到的 kind
            prev = merged[-1]
            merged[-1] = Span(prev.kind, prev.start, max(prev.end, s.end))
        else:
            merged.append(s)
    return merged


def char_mask(text: str, spans: Optional[Sequence[Span]] = None) -> List[bool]:
    """把 span 展开成逐字符的布尔掩码。"""
    spans = list(spans) if spans is not None else detect_spans(text)
    mask = [False] * len(text)
    for s in spans:
        for i in range(max(0, s.start), min(len(text), s.end)):
            mask[i] = True
    return mask


def token_mask(offsets: Sequence[Tuple[int, int]], char_flags: Sequence[bool]) -> List[bool]:
    """把字符掩码映射到 token 掩码（tokenizer 需提供 offset mapping）。"""
    out: List[bool] = []
    for start, end in offsets:
        out.append(any(char_flags[start:end]) if end > start else False)
    return out


def keep_indices(
    token_flags: Sequence[bool],
    keep_ratio: float = 0.25,
    always_keep_ratio: float = 1.0,
) -> List[int]:
    """生成有损压缩时保留的 token 下标。

    规则：细节 token 全保留；其余按 ``keep_ratio`` 均匀保留（规则版无排序信号）。
    """
    idx: List[int] = []
    n = len(token_flags)
    stride = max(1, int(round(1.0 / max(keep_ratio, 1e-6)))) if keep_ratio < 1.0 else 1
    for i, flag in enumerate(token_flags):
        if flag and always_keep_ratio > 0:
            idx.append(i)
        elif keep_ratio >= 1.0:
            idx.append(i)
        elif i % stride == 0:
            idx.append(i)
    if not idx:
        idx = list(range(n))
    return idx
