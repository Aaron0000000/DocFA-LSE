"""M0：把融合矩阵热启动为基座 o_proj 权重（不训练），看独立读能不能承载信息。

与 exp2 的两处差异：
  1. hook 挂在 self_attn 上，用 inputs[0]（已过 input_layernorm）算 q —— 与模型内部一致；
  2. 注入点是注意力输出：attn_output + g·o_proj(read_out)。

四个臂：context / slot_zero / slot_warm / no_doc。
结果写 results/exp3_m0_warmstart.json。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from docfa.backends.hf import HFBackend, _iter_kv
from docfa.reader import SlotReader, dense_cross_attention
from docfa.rope import apply_rope
from docfa.slot import DocumentSlot
from docfa.types import SlotMeta

OUT = Path(__file__).parent / "results"
MODEL_DEFAULT = os.environ.get("DOCFA_MODEL", "Qwen/Qwen2.5-Coder-1.5B")
ARMS = ("context", "slot_zero", "slot_warm", "no_doc")

_ROW = re.compile(r"^\|\s*([^|]+?)\s*\|\s*([\d,]+)\s*\|\s*([\d,]+)\s*\|$")


def parse_doc(text: str):
    rows = []
    for line in text.splitlines():
        m = _ROW.match(line.strip())
        if m and m.group(1) not in ("项目", "---"):
            rows.append((m.group(1), m.group(2), m.group(3)))
    unit = "千元" if "千元" in text else ("万元" if "万元" in text else "元")
    return rows, unit


def build_tasks(seed: int = 7, n_docs: int = 4, q_per_doc: int = 5):
    from docfa.eval.synthetic import build_dataset

    tasks = []
    for ex in build_dataset(n_docs, seed=seed):
        rows, unit = parse_doc(ex.doc)
        for item, v2022, v2023 in rows[:q_per_doc]:
            tasks.append(
                {"doc": ex.doc, "question": f"{item}2023 年的金额是多少{unit}？", "gold": v2023, "distractor": v2022}
            )
    return tasks


def mean_logprob(logits: torch.Tensor, ids, start: int) -> float:
    lp = torch.log_softmax(logits[0].float(), dim=-1)
    total, n = 0.0, 0
    for i in range(start, len(ids)):
        total += float(lp[i - 1, ids[i]])
        n += 1
    return total / max(1, n)


def cuda_time(fn):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = fn()
    torch.cuda.synchronize()
    return out, (time.perf_counter() - t0) * 1000.0


def attn_hooks(backend, reader, slot, cos, sin, warm: bool, stats: dict):
    model = backend.model
    dh = backend.head_dim
    n_heads = backend.d_model // dh

    def build(layer: int):
        attn = model.model.layers[layer].self_attn

        def hook(module, args, kwargs, output):
            # Qwen2 用关键字传参：hidden_states 在 kwargs 里，args 可能为空
            h_in = kwargs.get("hidden_states") if kwargs else None
            if h_in is None:
                h_in = args[0]
            b, l, _ = h_in.shape
            q = attn.q_proj(h_in).view(b, l, n_heads, dh).transpose(1, 2).float()

            anchor = slot.meta.n_tokens
            pos = torch.arange(anchor, anchor + l, device=q.device)
            q = apply_rope(q, cos[pos].unsqueeze(0).unsqueeze(1), sin[pos].unsqueeze(0).unsqueeze(1))

            k, v = slot.kv[layer]
            o, _ = dense_cross_attention(q, k.unsqueeze(0), v.unsqueeze(0))
            o = o.transpose(1, 2).reshape(b, l, n_heads * dh).to(h_in.dtype)

            out = output[0] if isinstance(output, (tuple, list)) else output
            if warm:
                delta = attn.o_proj(o)
                stats.setdefault("delta", []).append(float(delta.float().norm() / out.float().norm().clamp_min(1e-6)))
                out = out + delta
            if isinstance(output, (tuple, list)):
                return (out,) + tuple(output[1:])
            return out

        return hook

    pairs = []
    for layer in range(backend.num_layers):
        pairs.append((model.model.layers[layer].self_attn, build(layer)))
    return pairs


def score_arm(model, tok, dev, backend, slot, cos, sin, doc_tasks, ids, mode: str):
    handles = []
    stats: dict = {}
    if mode in ("slot_zero", "slot_warm"):
        reader = SlotReader(cos, sin)
        pairs = attn_hooks(backend, reader, slot, cos, sin, mode == "slot_warm", stats)
        handles = [m.register_forward_hook(h, with_kwargs=True) for m, h in pairs]

    rows, lat = [], []
    try:
        for t in doc_tasks:
            suffix = f"\n\n问题：{t['question']}\n答案："
            suffix_ids = tok(suffix, add_special_tokens=False).input_ids
            ctx_ids = ids + suffix_ids
            sc = {}
            for ck in ("gold", "distractor"):
                cand_ids = tok(t[ck], add_special_tokens=False).input_ids
                seq = (ctx_ids if mode == "context" else suffix_ids) + cand_ids
                start = len(ctx_ids) if mode == "context" else len(suffix_ids)
                with torch.no_grad():
                    logits, ms = cuda_time(
                        lambda: model(input_ids=torch.tensor([seq], device=dev), use_cache=False).logits
                    )
                sc[ck] = mean_logprob(logits, seq, start)
                lat.append(ms)
            rows.append((sc["gold"], sc["distractor"]))
    finally:
        for h in handles:
            h.remove()
    return rows, lat, stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL_DEFAULT)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-docs", type=int, default=4)
    args = ap.parse_args()

    torch.manual_seed(0)
    dev = args.device

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    try:
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, attn_implementation="sdpa")
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    model = model.to(dev).eval()
    backend = HFBackend(model, tok, device=dev, dtype=torch.bfloat16)

    tasks = build_tasks(n_docs=args.max_docs)
    docs = list(dict.fromkeys(t["doc"] for t in tasks))
    doc_ids = {d: tok(d, add_special_tokens=False).input_ids for d in docs}
    print(f"model={args.model} tasks={len(tasks)} docs={len(docs)} doc_tokens={[len(v) for v in doc_ids.values()]}")

    agg = {a: {"correct": 0, "n": 0, "lat": [], "margins": []} for a in ARMS}
    all_delta = []

    for doc_i, doc in enumerate(docs):
        ids = doc_ids[doc]
        with torch.no_grad():
            pre = model(input_ids=torch.tensor([ids], device=dev), use_cache=True)
        kv_slot = [(k[0].detach().float(), v[0].detach().float()) for k, v in _iter_kv(pre.past_key_values)]
        meta = SlotMeta(slot_id=f"s{doc_i}", doc_id=f"d{doc_i}", content_hash=str(doc_i), n_tokens=len(ids))
        slot = DocumentSlot(meta, kv=kv_slot, pi=torch.zeros(64))
        cos, sin = backend.rope_cache()
        cos, sin = cos.to(dev), sin.to(dev)
        doc_tasks = [x for x in tasks if x["doc"] == doc]

        for arm in ARMS:
            rows, lat, stats = score_arm(model, tok, dev, backend, slot, cos, sin, doc_tasks, ids, arm)
            for g, d in rows:
                agg[arm]["correct"] += int(g > d)
                agg[arm]["margins"].append(g - d)
                agg[arm]["n"] += 1
            agg[arm]["lat"].extend(lat)
            if arm == "slot_warm" and stats.get("delta"):
                all_delta.extend(stats["delta"])

    summary = {}
    for a, row in agg.items():
        n = max(1, row["n"])
        summary[a] = {
            "acc": round(row["correct"] / n, 4),
            "n": row["n"],
            "mean_margin": round(sum(row["margins"]) / n, 4),
            "lat_ms_mean": round(sum(row["lat"]) / len(row["lat"]), 2) if row["lat"] else None,
        }

    delta_stats = (
        {
            "mean": round(sum(all_delta) / len(all_delta), 4),
            "max": round(max(all_delta), 4),
            "min": round(min(all_delta), 4),
            "n": len(all_delta),
        }
        if all_delta
        else {}
    )

    payload = {"model": args.model, "quant": "bf16", "n_tasks": len(tasks), "arms": summary, "delta_ratio": delta_stats}
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "exp3_m0_warmstart.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== arms ===")
    for a, v in summary.items():
        print(f"  {a:10s} acc={v['acc']:.3f} margin={v['mean_margin']:+.3f} lat={v['lat_ms_mean']} ms")
    print(f"\n  ||delta|| / ||attn_out|| = {delta_stats}")
    print(f"\nsaved -> {path}")


if __name__ == "__main__":
    main()
