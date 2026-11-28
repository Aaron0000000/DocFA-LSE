"""M1 数据：多模板合成文档 + 表格/要点两种结构。"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

UNITS = ["千元", "万元", "元"]
ITEMS = ["研发费用", "销售费用", "管理费用", "营业成本", "研发投入", "销售毛利", "经营现金流"]
PREFIX = ["远山", "北辰", "联合", "恒远", "启明", "中科", "南方", "东方"]
SUFFIX = ["科技", "制造", "医药", "能源", "数据", "材料"]

QUESTION_TEMPLATES_GLUED = [
    "{company}{year} 年{item}是多少{unit}？",
    "根据文档，{item}在 {year} 年的数值是？",
    "{year} 年 {item} 的金额是多少？",
    "文档中 {item} {year} 年的具体数字？",
]

QUESTION_TEMPLATES_FIXED = [
    "{company} 在 {year} 年 {item} 的金额是多少{unit}？",
    "根据文档，{item} 在 {year} 年的数值是？",
    "{year} 年 {item} 的金额是多少？",
    "文档中 {item} {year} 年的具体数字？",
]

QUESTION_TEMPLATES = QUESTION_TEMPLATES_GLUED


@dataclass
class Doc:
    text: str
    company: str
    year: int
    unit: str
    style: str
    values: dict = field(default_factory=dict)  # item -> {year: value}


def make_doc(rng: random.Random, style: str = "table", question_style: str = "glued") -> Doc:
    year = rng.choice([2023, 2024])
    unit = rng.choice(UNITS)
    items = rng.sample(ITEMS, rng.randint(3, 5))
    company = rng.choice(PREFIX) + rng.choice(SUFFIX) + f"{rng.randint(1, 99):02d}"
    values = {it: {year - 1: rng.randrange(10_000, 9_999_999), year: rng.randrange(10_000, 9_999_999)} for it in items}
    sep = " " if question_style == "fixed" else ""

    if style == "table":
        lines = [
            f"{company}{sep}{year} 年度财务摘要",
            f"金额单位：人民币{unit}",
            "",
            f"| 项目 | {year - 1} | {year} |",
            "| --- | --- | --- |",
        ]
        for it in items:
            lines.append(f"| {it} | {values[it][year - 1]:,} | {values[it][year]:,} |")
        lines += ["", f"注：以上数据经审计，金额单位为人民币{unit}。"]
    else:  # bullet / prose
        lines = [f"{company}{sep}{year} 年度经营要点", f"本文金额单位为人民币{unit}。", ""]
        for it in items:
            lines.append(f"- {it}：{year - 1} 年为 {values[it][year - 1]:,}，{year} 年为 {values[it][year]:,}。")
        if question_style == "fixed":
            lines.append(f"以上为 {company} {year} 年度主要科目。")
        else:
            lines.append(f"以上为{company}{year} 年度主要科目。")
    return Doc("\n".join(lines), company, year, unit, style, values)


def make_questions(doc: Doc, rng: random.Random, n: int = 10, question_style: str = "glued"):
    items = list(doc.values.keys())
    templates = QUESTION_TEMPLATES_FIXED if question_style == "fixed" else QUESTION_TEMPLATES_GLUED
    out = []
    for _ in range(n):
        item = rng.choice(items)
        tpl = rng.choice(templates)
        q = tpl.format(company=doc.company, year=doc.year, item=item, unit=doc.unit)
        gold = f"{doc.values[item][doc.year]:,}"
        other_items = [x for x in items if x != item]
        if other_items:
            d_item = rng.choice(other_items)
            distractor = f"{doc.values[d_item][doc.year]:,}"
        else:
            distractor = f"{doc.values[item][doc.year - 1]:,}"
        out.append({"question": q, "gold": gold, "distractor": distractor})
    return out


def build_corpus(n_docs: int, q_per_doc: int, style: str, seed: int, question_style: str = "glued"):
    rng = random.Random(seed)
    docs, pairs = [], []
    for _ in range(n_docs):
        d = make_doc(rng, style, question_style=question_style)
        docs.append(d)
        for qa in make_questions(d, rng, q_per_doc, question_style=question_style):
            pairs.append({"doc": d, "question": qa["question"], "gold": qa["gold"], "distractor": qa["distractor"]})
    return docs, pairs
