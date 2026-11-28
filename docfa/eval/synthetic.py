"""合成「细节探测集」。见设计文档 §6.3 数据构造。

每一条包含：
  * 一篇带数字表格的文档（gold 细节藏在表格单元格里）
  * 一个问题（数值型，必须逐字精确）
  * gold 答案与 gold span
  * 若干**干扰文档**（同模板、不同数字）—— 用于测干扰 KL 与归属错误

真实实验应替换为 LongBench / ∞Bench / MultiHop-RAG + 内部文档。
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import List

_ITEMS = ["研发费用", "销售费用", "管理费用", "营业成本"]
_UNITS = ["千元", "万元"]


@dataclass
class Example:
    doc: str
    question: str
    gold: str
    gold_span: str
    distractors: List[str] = field(default_factory=list)
    meta: dict = field(default_factory=dict)


def _fmt(n: int) -> str:
    return f"{n:,}"


def make_doc(year: int, rng: random.Random, company: str) -> tuple:
    items = {}
    for it in _ITEMS:
        items[it] = {"2022": rng.randrange(100_000, 2_000_000), "2023": rng.randrange(100_000, 2_000_000)}
    unit = rng.choice(_UNITS)
    pct = rng.randint(3, 40)

    lines = [
        f"{company}{year} 年度财务摘要",
        f"本报告经审计，除特别说明外，金额单位为人民币{unit}。",
        "",
        "| 项目 | 2022 | 2023 |",
        "| --- | --- | --- |",
    ]
    for it in _ITEMS:
        lines.append(f"| {it} | {_fmt(items[it]['2022'])} | {_fmt(items[it]['2023'])} |")
    lines += [
        "",
        f"管理层讨论：{year} 年研发投入较上年增长 {pct}%，主要来自新架构研发。",
        f"注：本文所有金额均以人民币{unit}计。",
    ]
    return "\n".join(lines), items, unit


def build_dataset(n: int = 40, seed: int = 7) -> List[Example]:
    rng = random.Random(seed)
    out: List[Example] = []
    for i in range(n):
        company = f"示例科技{i:03d}"
        year = rng.choice([2023, 2024])
        doc, items, unit = make_doc(year, rng, company)
        item = rng.choice(_ITEMS)
        gold = _fmt(items[item]["2023"])
        question = f"{company}{year} 年{item}是多少{unit}？请给出精确数字。"

        distractors = []
        for j in range(2):
            d_doc, _, _ = make_doc(year, rng, f"干扰公司{j}")
            distractors.append(d_doc)

        out.append(
            Example(
                doc=doc,
                question=question,
                gold=gold,
                gold_span=gold,
                distractors=distractors,
                meta={"company": company, "year": year, "item": item, "unit": unit},
            )
        )
    return out


def find_span(doc: str, gold: str) -> tuple:
    start = doc.find(gold)
    return (start, start + len(gold)) if start >= 0 else (0, 0)
