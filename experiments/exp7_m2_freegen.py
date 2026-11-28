"""M2：自由生成 + 跨文档干扰（few-shot 版）。

模型是 base 模型，零样本会续写题干；先用两个 few-shot 例子把输出格式固定成「只给数字」。

每个样本有 A（目标）与 B（干扰）两篇文档：科目名、年份、单位相同，公司与数字不同。
题干点名公司，必须靠公司名选对来源。

五臂：context_target / context_both / slot_A / slot_AB / no_doc。
slot 臂沿用 M1 训练出的 336 个带符号逐头权重（本实验不再训练）。

结果写 results/exp7_m2_freegen.json。
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import exp4_m1_train_gates as m1

OUT = HERE / "results"
MODEL_DEFAULT = os.environ.get("DOCFA_MODEL", "Qwen/Qwen2.5-Coder-1.5B")

ITEMS = ["研发费用", "销售费用", "管理费用", "营业成本", "研发投入", "销售毛利"]
UNITS = ["千元", "万元", "元"]
PREFIX = ["远山", "北辰", "联合", "恒远", "启明"]
SUFFIX = ["科技", "制造", "医药", "能源"]

NUM = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")

SHOTS_GLUED = """文档：
| 项目 | 2021 | 2022 |
| --- | --- | --- |
| 管理费用 | 55,555 | 66,666 |

问题：甲公司2022 年管理费用是多少万元？
答案：66,666

文档：
| 项目 | 2021 | 2022 |
| --- | --- | --- |
| 营业成本 | 12,345 | 23,456 |

问题：乙公司2022 年营业成本是多少万元？
答案：23,456

"""

SHOTS_FIXED = """文档：
| 项目 | 2021 | 2022 |
| --- | --- | --- |
| 管理费用 | 55,555 | 66,666 |

问题：甲公司 在 2022 年 管理费用 的金额是多少万元？
答案：66,666

文档：
| 项目 | 2021 | 2022 |
| --- | --- | --- |
| 营业成本 | 12,345 | 23,456 |

问题：乙公司 在 2022 年 营业成本 的金额是多少万元？
答案：23,456

"""

SHOT_NUMBERS = ("55,555", "66,666", "12,345", "23,456")


def make_prompt(docs, question: str, question_style: str = "fixed") -> str:
    head = SHOTS_FIXED if question_style == "fixed" else SHOTS_GLUED
    if docs:
        head += "文档：\n" + "\n\n".join(docs) + "\n\n"
    return head + "问题：" + question + "\n答案："


@dataclass
class Pair:
    company_a: str
    company_b: str
    year: int
    unit: str
    items: list
    va: dict
    vb: dict
    text_a: str
    text_b: str


def render(company, year, unit, items, values, question_style: str = "fixed") -> str:
    sep = " " if question_style == "fixed" else ""
    note = f"注：以上为 {company} 经审计数据。" if question_style == "fixed" else f"注：以上为{company}经审计数据。"
    lines = [
        f"{company}{sep}{year} 年度财务摘要",
        f"金额单位：人民币{unit}",
        "",
        f"| 项目 | {year - 1} | {year} |",
        "| --- | --- | --- |",
    ]
    for it in items:
        lines.append(f"| {it} | {values[it][year - 1]:,} | {values[it][year]:,} |")
    lines += ["", note]
    return "\n".join(lines)


def format_question(company: str, year: int, item: str, unit: str, question_style: str = "fixed") -> str:
    if question_style == "fixed":
        return f"{company} 在 {year} 年 {item} 的金额是多少{unit}？"
    return f"{company}{year} 年{item}是多少{unit}？"


def build_pairs(n: int, seed: int = 11, question_style: str = "fixed"):
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        year = rng.choice([2023, 2024])
        unit = rng.choice(UNITS)
        items = rng.sample(ITEMS, 3)
        ca = rng.choice(PREFIX) + rng.choice(SUFFIX) + f"{rng.randint(1, 99):02d}"
        cb = rng.choice(PREFIX) + rng.choice(SUFFIX) + f"{rng.randint(1, 99):02d}"
        while cb == ca:
            cb = rng.choice(PREFIX) + rng.choice(SUFFIX) + f"{rng.randint(1, 99):02d}"
        va = {it: {year - 1: rng.randrange(10_000, 9_999_999), year: rng.randrange(10_000, 9_999_999)} for it in items}
        vb = {it: {year - 1: rng.randrange(10_000, 9_999_999), year: rng.randrange(10_000, 9_999_999)} for it in items}
        for it in items:
            while vb[it][year] == va[it][year]:
                vb[it][year] = rng.randrange(10_000, 9_999_999)
        out.append(
            Pair(
                ca,
                cb,
                year,
                unit,
                items,
                va,
                vb,
                render(ca, year, unit, items, va, question_style=question_style),
                render(cb, year, unit, items, vb, question_style=question_style),
            )
        )
    return out


def parse_number(text: str):
    m = NUM.search(text.replace("，", ","))
    return m.group(0) if m else None


def numeric_equal(a: str, b: str) -> bool:
    try:
        return abs(float(a.replace(",", "")) - float(b.replace(",", ""))) < 1e-6
    except Exception:
        return False


def classify_output(num: str | None, pair: Pair, item: str) -> tuple[str, str]:
    """返回 (五分类粗类, 细粒度来源类)。

    五分类粗类：gold / b_same_year / prev_year / other_number / no_number
    """
    if num is None:
        return "no_number", "no_number"
    y = pair.year
    prev = y - 1
    if numeric_equal(num, f"{pair.va[item][y]:,}"):
        return "gold", "gold"
    if numeric_equal(num, f"{pair.vb[item][y]:,}"):
        return "b_same_year", "b_same_item_curr"
    if numeric_equal(num, f"{pair.va[item][prev]:,}"):
        return "prev_year", "a_same_item_prev"
    if numeric_equal(num, f"{pair.vb[item][prev]:,}"):
        return "prev_year", "b_same_item_prev"
    for other in pair.items:
        if other == item:
            continue
        if numeric_equal(num, f"{pair.va[other][y]:,}"):
            return "other_number", "a_other_item_curr"
        if numeric_equal(num, f"{pair.vb[other][y]:,}"):
            return "other_number", "b_other_item_curr"
        if numeric_equal(num, f"{pair.va[other][prev]:,}"):
            return "prev_year", "a_other_item_prev"
        if numeric_equal(num, f"{pair.vb[other][prev]:,}"):
            return "prev_year", "b_other_item_prev"
    for sn in SHOT_NUMBERS:
        if numeric_equal(num, sn):
            return "other_number", "shot_number"
    return "other_number", "fabricated_or_garbled"


class _Doc:
    __slots__ = ("text",)

    def __init__(self, text: str):
        self.text = text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL_DEFAULT)
    ap.add_argument("--n-pairs", type=int, default=20)
    ap.add_argument("--max-new", type=int, default=10)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--gate-mode", default="trained", choices=["trained", "warm"])
    ap.add_argument("--question-style", default="fixed", choices=["glued", "fixed"])
    ap.add_argument("--gates", default=None, help="门控 JSON 路径（默认按 question-style 自动选择）")
    ap.add_argument("--out", default=None, help="输出 JSON 文件名（位于 experiments/results/）")
    ap.add_argument("--arms", default="no_doc,context_target,context_both,slot_A,slot_AB")
    args = ap.parse_args()

    torch.manual_seed(0)
    dev = args.device

    if args.gates is not None:
        gates_path = Path(args.gates)
        if not gates_path.is_absolute():
            gates_path = OUT / gates_path if (OUT / gates_path).exists() else Path(args.gates)
    else:
        default_gate = "exp4_m1_gates_fixed.json" if args.question_style == "fixed" else "exp4_m1_gates.json"
        gates_path = OUT / default_gate

    gate_payload = json.loads(gates_path.read_text(encoding="utf-8"))
    matrix = gate_payload["gates"]["matrix"]
    if args.gate_mode == "warm":
        matrix = [[1.0] * len(m) for m in matrix]

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    try:
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, attn_implementation="sdpa")
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    model = model.to(dev).eval()
    model.requires_grad_(False)
    backend = m1.HFBackend(model, tok, device=dev, dtype=torch.bfloat16)
    backend._cos, backend._sin = backend._cos.to(dev), backend._sin.to(dev)
    w32 = {i: model.model.layers[i].self_attn.o_proj.weight.detach().float() for i in range(backend.num_layers)}

    gate_bank = m1.GateBank(backend.num_layers, backend.d_model // backend.head_dim).to(dev)
    with torch.no_grad():
        gate_bank.g.copy_(torch.tensor(matrix, device=dev, dtype=torch.float32))

    pairs = build_pairs(args.n_pairs, question_style=args.question_style)
    tasks = []
    for p_idx, p in enumerate(pairs):
        for it in p.items:
            tasks.append(
                {
                    "pair_idx": p_idx,
                    "pair": p,
                    "item": it,
                    "question": format_question(p.company_a, p.year, it, p.unit, question_style=args.question_style),
                    "gold": f"{p.va[it][p.year]:,}",
                    "distractor": f"{p.vb[it][p.year]:,}",
                    "a_prev": f"{p.va[it][p.year - 1]:,}",
                    "b_prev": f"{p.vb[it][p.year - 1]:,}",
                }
            )
    print(f"style={args.question_style} gates={gates_path.name} gate_mode={args.gate_mode} pairs={len(pairs)} tasks={len(tasks)}")

    slots_a = {i: m1.build_slot(backend, _Doc(p.text_a), i, dev) for i, p in enumerate(pairs)}
    slots_b = {i: m1.build_slot(backend, _Doc(p.text_b), 1000 + i, dev) for i, p in enumerate(pairs)}

    def gen_plain(prompt: str) -> str:
        ids = tok(prompt, add_special_tokens=False).input_ids
        with torch.no_grad():
            out = model.generate(
                input_ids=torch.tensor([ids], device=dev),
                max_new_tokens=args.max_new,
                do_sample=False,
                pad_token_id=tok.eos_token_id,
            )
        return tok.decode(out[0, len(ids) :], skip_special_tokens=True)

    def gen_slot(prompt: str, active_slots) -> str:
        ids = tok(prompt, add_special_tokens=False).input_ids
        seq = list(ids)
        state = {"pos": 0}
        handles = []
        for slot in active_slots:
            handles.extend(m1.make_hooks(backend, slot, backend._cos, backend._sin, gate_bank, w32, pos_state=state))
        past = None
        produced = []
        try:
            for _ in range(args.max_new):
                cur = seq if past is None else [seq[-1]]
                state["pos"] = 0 if past is None else len(seq) - 1
                with torch.no_grad():
                    out = model(input_ids=torch.tensor([cur], device=dev), past_key_values=past, use_cache=True)
                past = out.past_key_values
                nxt = int(out.logits[0, -1].argmax())
                produced.append(nxt)
                seq.append(nxt)
                if nxt == tok.eos_token_id:
                    break
        finally:
            for h in handles:
                h.remove()
        return tok.decode(produced, skip_special_tokens=True)

    coarse_keys = ("gold", "b_same_year", "prev_year", "other_number", "no_number")
    fine_keys = (
        "gold",
        "b_same_item_curr",
        "a_same_item_prev",
        "b_same_item_prev",
        "a_other_item_curr",
        "b_other_item_curr",
        "a_other_item_prev",
        "b_other_item_prev",
        "shot_number",
        "fabricated_or_garbled",
        "no_number",
    )

    results = {}
    qstyle = args.question_style
    for arm in [a for a in args.arms.split(",") if a]:
        coarse_counts = {k: 0 for k in coarse_keys}
        fine_counts = {k: 0 for k in fine_keys}
        lat = []
        records = []
        for t_idx, t in enumerate(tasks):
            p = t["pair"]
            idx = t["pair_idx"]
            if arm == "no_doc":
                fn = lambda q=t["question"]: gen_plain(make_prompt([], q, qstyle))
            elif arm == "context_target":
                fn = lambda q=t["question"], d=p.text_a: gen_plain(make_prompt([d], q, qstyle))
            elif arm == "context_both":
                fn = lambda q=t["question"], d1=p.text_a, d2=p.text_b: gen_plain(make_prompt([d1, d2], q, qstyle))
            elif arm == "slot_A":
                fn = lambda q=t["question"], i=idx: gen_slot(make_prompt([], q, qstyle), [slots_a[i]])
            elif arm == "slot_AB":
                fn = lambda q=t["question"], i=idx: gen_slot(make_prompt([], q, qstyle), [slots_a[i], slots_b[i]])
            else:
                raise ValueError(f"Unknown arm: {arm}")

            t0 = time.perf_counter()
            text = fn()
            dt_ms = (time.perf_counter() - t0) * 1000
            lat.append(dt_ms)

            num = parse_number(text)
            coarse, fine = classify_output(num, p, t["item"])
            coarse_counts[coarse] += 1
            fine_counts[fine] += 1

            records.append(
                {
                    "task_idx": t_idx,
                    "pair_idx": idx,
                    "company_a": p.company_a,
                    "company_b": p.company_b,
                    "year": p.year,
                    "item": t["item"],
                    "q": t["question"],
                    "gold": t["gold"],
                    "b_same_year": t["distractor"],
                    "a_prev_year": t["a_prev"],
                    "b_prev_year": t["b_prev"],
                    "out": text.strip(),
                    "num": num,
                    "category": coarse,
                    "fine_category": fine,
                    "lat_ms": round(dt_ms, 1),
                }
            )

        n = len(tasks)
        breakdown = {k: round(coarse_counts[k] / n, 4) for k in coarse_keys}
        fine_breakdown = {k: round(fine_counts[k] / n, 4) for k in fine_keys}
        results[arm] = {
            "em": breakdown["gold"],
            "distractor_rate": breakdown["b_same_year"],
            "prev_year_rate": breakdown["prev_year"],
            "other_number_rate": breakdown["other_number"],
            "no_number_rate": breakdown["no_number"],
            "breakdown": breakdown,
            "breakdown_counts": coarse_counts,
            "fine_breakdown": fine_breakdown,
            "fine_counts": fine_counts,
            "lat_ms_mean": round(sum(lat) / len(lat), 1),
            "records": records,
        }
        print(
            f"{arm:15s} gold={breakdown['gold']:.3f} b_curr={breakdown['b_same_year']:.3f} "
            f"prev={breakdown['prev_year']:.3f} other={breakdown['other_number']:.3f} "
            f"nonum={breakdown['no_number']:.3f} lat={results[arm]['lat_ms_mean']} ms"
        )

    out_name = args.out or f"exp7_m2_freegen_{args.question_style}_{args.gate_mode}.json"
    out_path = OUT / out_name
    payload = {
        "model": args.model,
        "n_tasks": len(tasks),
        "max_new": args.max_new,
        "prompt": "few_shot_2",
        "question_style": args.question_style,
        "gate_mode": args.gate_mode,
        "gates_file": gates_path.name,
        "arms": results,
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nsaved -> {out_path}")


if __name__ == "__main__":
    main()
