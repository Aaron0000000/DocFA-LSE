"""评测指标。见设计文档 §七 与 §8 验收标准。

九类指标里，这里实现最关键的四个（其余属于系统指标，见 eval/runner.py）：

  * 数值 EM —— 编造型幻觉的直接度量
  * span recall —— 引用是否真的落在原文的细节上
  * citation precision / recall —— 归属错误（attribution error）
  * 干扰 KL —— 「无关文档不许改变答案」的度量
"""

from __future__ import annotations

import re
from typing import Iterable, Optional, Sequence, Tuple

import torch

_NUM = re.compile(r"[-+]?\d+(?:\.\d+)?")


def _as_number(s: str) -> Optional[float]:
    if s is None:
        return None
    m = _NUM.search(str(s).replace(",", "").replace("，", ""))
    if not m:
        return None
    try:
        return float(m.group(0))
    except ValueError:
        return None


def numeric_em(pred: str, gold: str, rel_tol: float = 1e-6) -> float:
    p, g = _as_number(pred), _as_number(gold)
    if p is None or g is None:
        return float(str(pred).strip().lower() == str(gold).strip().lower())
    return float(abs(p - g) <= rel_tol * max(1.0, abs(g)))


def _char_spans(text: str, spans: Iterable[Tuple[int, int]]) -> set:
    out = set()
    for s, e in spans:
        out.update(range(s, e))
    return out


def span_recall(pred_spans: Sequence[Tuple[int, int]], gold_spans: Sequence[Tuple[int, int]]) -> float:
    pred = _char_spans("", pred_spans)
    gold = _char_spans("", gold_spans)
    if not gold:
        return 1.0
    return len(pred & gold) / len(gold)


def span_f1(pred_spans: Sequence[Tuple[int, int]], gold_spans: Sequence[Tuple[int, int]]) -> float:
    pred = _char_spans("", pred_spans)
    gold = _char_spans("", gold_spans)
    if not pred and not gold:
        return 1.0
    if not pred or not gold:
        return 0.0
    inter = len(pred & gold)
    precision = inter / len(pred)
    recall = inter / len(gold)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def citation_pr(pred_slots: Sequence[str], gold_slots: Sequence[str]) -> Tuple[float, float]:
    pred, gold = set(pred_slots), set(gold_slots)
    if not pred:
        return 0.0, 0.0
    inter = len(pred & gold)
    return inter / len(pred), (inter / len(gold) if gold else 0.0)


def kl_divergence(logits_p: torch.Tensor, logits_q: torch.Tensor) -> float:
    """KL(P || Q)，对最后一维做 softmax，按 token 平均。"""
    lp = torch.log_softmax(logits_p.float(), dim=-1)
    lq = torch.log_softmax(logits_q.float(), dim=-1)
    return float((lp.exp() * (lp - lq)).sum(dim=-1).mean())


def table_cell_acc(pred: str, gold: str) -> float:
    norm = lambda s: re.sub(r"[\s,，]", "", str(s)).strip()
    return float(norm(pred) == norm(gold))


def mean(xs: Iterable[float]) -> float:
    xs = list(xs)
    return sum(xs) / len(xs) if xs else 0.0
