"""M1 归因分析：训练出来的增益，来自"选头"还是"带符号的放大"？

同一批留出题，六个臂：
  warm      全 1.0（= M0 热启动）
  trained   训练得到的门控（可为负、可达 ±9）
  clamp01   把门控压到 [0,1]
  binary    门控 >0.5 记 1，否则 0
  context   文档在上下文
  no_doc    无文档

结果写 results/exp5_m1_analysis.json。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import exp4_m1_train_gates as m1
from m1_data import build_corpus

OUT = HERE / "results"


def make_gate_bank(matrix, dev):
    gb = m1.GateBank(len(matrix), len(matrix[0])).to(dev)
    with torch.no_grad():
        gb.g.copy_(torch.tensor(matrix, device=dev, dtype=torch.float32))
    return gb


def eval_slot_arm(backend, slots, pairs, cos, sin, gb, w32, dev):
    correct, margins = 0, []
    for p in pairs:
        sc = {}
        for key in ("gold", "distractor"):
            seq = p["suffix_ids"] + p[f"{key}_ids"]
            logits = m1.forward_seq(backend, slots[p["doc_id"]], cos, sin, gb, w32, seq, dev)
            sc[key] = m1.mean_logprob(logits, seq, len(p["suffix_ids"]))
        correct += int(sc["gold"] > sc["distractor"])
        margins.append(sc["gold"] - sc["distractor"])
    n = max(1, len(pairs))
    return correct / n, sum(margins) / n


def eval_plain_arm(backend, slots, pairs, dev, use_doc: bool):
    correct, margins = 0, []
    model = backend.model
    for p in pairs:
        slot = slots[p["doc_id"]]
        sc = {}
        for key in ("gold", "distractor"):
            cand = p[f"{key}_ids"]
            seq = (slot.token_ids if use_doc else []) + p["suffix_ids"] + cand
            start = len(seq) - len(cand)
            with torch.no_grad():
                logits = model(input_ids=torch.tensor([seq], device=dev)).logits
            sc[key] = m1.mean_logprob(logits, seq, start)
        correct += int(sc["gold"] > sc["distractor"])
        margins.append(sc["gold"] - sc["distractor"])
    n = max(1, len(pairs))
    return correct / n, sum(margins) / n


def main() -> None:
    payload = json.loads((OUT / "exp4_m1_gates.json").read_text(encoding="utf-8"))
    matrix = payload["gates"]["matrix"]
    dev = "cuda"

    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_path = payload["model"]
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    try:
        model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16, attn_implementation="sdpa")
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    model = model.to(dev).eval()
    model.requires_grad_(False)
    backend = m1.HFBackend(model, tok, device=dev, dtype=torch.bfloat16)
    cos, sin = backend.rope_cache()
    cos, sin = cos.to(dev), sin.to(dev)
    w32 = {i: model.model.layers[i].self_attn.o_proj.weight.detach().float() for i in range(backend.num_layers)}

    train_docs, _ = build_corpus(80, 12, "table", seed=1)
    same_docs, same_pairs = build_corpus(12, 5, "table", seed=2)
    bullet_docs, bullet_pairs = build_corpus(12, 5, "bullet", seed=3)
    all_docs = train_docs + same_docs + bullet_docs

    slots = {i: m1.build_slot(backend, d, i, dev) for i, d in enumerate(all_docs)}
    for pairs, off, per in ((same_pairs, 80, 5), (bullet_pairs, 92, 5)):
        for k, item in enumerate(pairs):
            item["doc_id"] = off + k // per
    same_pairs = m1.prepare_pairs(same_pairs, tok)
    bullet_pairs = m1.prepare_pairs(bullet_pairs, tok)

    g = torch.tensor(matrix)
    variants = {
        "warm": torch.ones_like(g),
        "trained": g,
        "clamp01": g.clamp(0, 1),
        "binary": (g > 0.5).float(),
    }

    results = {}
    for name, mat in variants.items():
        gb = make_gate_bank(mat.tolist(), dev)
        r = {}
        for split, pairs in (("same", same_pairs), ("bullet", bullet_pairs)):
            acc, margin = eval_slot_arm(backend, slots, pairs, cos, sin, gb, w32, dev)
            r[split] = {"acc": round(acc, 4), "margin": round(margin, 4)}
        r["gate_stats"] = {
            "mean": round(float(mat.mean()), 3),
            "min": round(float(mat.min()), 3),
            "max": round(float(mat.max()), 3),
        }
        results[name] = r
        print(f"{name:8s} same={r['same']['acc']:.3f} bullet={r['bullet']['acc']:.3f} {r['gate_stats']}")

    for name, use_doc in (("context", True), ("no_doc", False)):
        r = {}
        for split, pairs in (("same", same_pairs), ("bullet", bullet_pairs)):
            acc, margin = eval_plain_arm(backend, slots, pairs, dev, use_doc)
            r[split] = {"acc": round(acc, 4), "margin": round(margin, 4)}
        results[name] = r
        print(f"{name:8s} same={r['same']['acc']:.3f} bullet={r['bullet']['acc']:.3f}")

    (OUT / "exp5_m1_analysis.json").write_text(
        json.dumps({"results": results, "steps": payload["steps"]}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\nsaved -> results/exp5_m1_analysis.json")


if __name__ == "__main__":
    main()
