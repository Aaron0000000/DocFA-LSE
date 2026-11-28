"""M1 归因续：增益到底来自"逐头选择"还是"整体放大"？

arms:
  uniform_c=1..8   所有头同一个标量 c（M0 的 c=1）
  trained          训练得到的 ±9 门控
  abs_trained      |trained|
结果写 results/exp6_m1_scale.json。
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
import exp5_m1_analysis as m5
from m1_data import build_corpus

OUT = HERE / "results"


def main() -> None:
    payload = json.loads((OUT / "exp4_m1_gates.json").read_text(encoding="utf-8"))
    matrix = torch.tensor(payload["gates"]["matrix"])
    dev = "cuda"

    from transformers import AutoModelForCausalLM, AutoTokenizer

    path = payload["model"]
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    try:
        model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, attn_implementation="sdpa")
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    model = model.to(dev).eval()
    model.requires_grad_(False)
    backend = m1.HFBackend(model, tok, device=dev, dtype=torch.bfloat16)
    cos, sin = backend.rope_cache()
    cos, sin = cos.to(dev), sin.to(dev)
    w32 = {i: model.model.layers[i].self_attn.o_proj.weight.detach().float() for i in range(backend.num_layers)}

    train_docs, _ = build_corpus(80, 12, "table", seed=1)
    same_docs, same_pairs = build_corpus(12, 5, "table", seed=2)
    bullet_docs, bullet_pairs = build_corpus(12, 5, "bullet", seed=3)
    slots = {i: m1.build_slot(backend, d, i, dev) for i, d in enumerate(train_docs + same_docs + bullet_docs)}

    for pairs, off, per in ((same_pairs, 80, 5), (bullet_pairs, 92, 5)):
        for k, item in enumerate(pairs):
            item["doc_id"] = off + k // per
    same_pairs = m1.prepare_pairs(same_pairs, tok)
    bullet_pairs = m1.prepare_pairs(bullet_pairs, tok)

    arms = {}
    for c in (1.0, 2.0, 3.0, 4.0, 6.0, 8.0):
        arms[f"uniform_{c:g}"] = torch.full_like(matrix, c)
    arms["trained"] = matrix
    arms["abs_trained"] = matrix.abs()

    results = {}
    for name, mat in arms.items():
        gb = m5.make_gate_bank(mat.tolist(), dev)
        r = {}
        for split, pairs in (("same", same_pairs), ("bullet", bullet_pairs)):
            acc, margin = m5.eval_slot_arm(backend, slots, pairs, cos, sin, gb, w32, dev)
            r[split] = {"acc": round(acc, 4), "margin": round(margin, 4)}
        r["stats"] = {"mean": round(float(mat.mean()), 3), "min": round(float(mat.min()), 3), "max": round(float(mat.max()), 3)}
        results[name] = r
        print(f"{name:12s} same={r['same']['acc']:.3f} bullet={r['bullet']['acc']:.3f} mean={r['stats']['mean']:.2f}")

    (OUT / "exp6_m1_scale.json").write_text(json.dumps({"results": results}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nsaved -> results/exp6_m1_scale.json")


if __name__ == "__main__":
    main()
