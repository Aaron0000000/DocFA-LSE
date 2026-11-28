"""实验二：单文档，四条路径的对照。

  context  : 文档 + 问题一起前向（标准做法）
  replay   : 文档 KV 预填一次并缓存，问题接着缓存前向
  slot     : 本设计的逐槽稠密读出 + 门控融合（融合矩阵零初始化 = 未训练）
  no_doc   : 不给文档（下界）

任务：表格数值抽取，二选一似然判别（gold 单元格 vs 同行上一年的数字）。
指标：正确率、每题耗时、文档 KV 占用。

两项校验：
  E1 context 与 replay 的 logits 是否相同（缓存重放是否等价）
  E2 第 0 层的「重放注意力」等于 per-slot 独立 softmax 还是 concat softmax

结果写 results/exp2_single_doc.json（原始数据，不覆盖）。
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import sys
import time
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from docfa.backends.hf import HFBackend, _iter_kv, rope_theta_of
from docfa.reader import SlotReader, dense_cross_attention
from docfa.rope import apply_rope, build_rope_cache
from docfa.slot import DocumentSlot
from docfa.types import SlotMeta

OUT = Path(__file__).parent / "results"
MODEL_DEFAULT = os.environ.get("DOCFA_MODEL", "Qwen/Qwen2.5-Coder-1.5B")
PI_DIM = 64
ARMS = ("context", "replay", "slot", "no_doc")


# ----------------------------------------------------------------------
def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).norm() / b.norm().clamp_min(1e-12))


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
                {
                    "doc": ex.doc,
                    "question": f"{item}2023 年的金额是多少{unit}？",
                    "gold": v2023,
                    "distractor": v2022,
                }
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


# ----------------------------------------------------------------------
def layer0_check(model, backend, tok, doc_ids, q_ids):
    """重放第 0 层的注意力输出 vs per-slot / concat 两种 softmax。"""
    dev = backend.device
    dh, H = backend.head_dim, backend.d_model // backend.head_dim
    with torch.no_grad():
        pre = model(input_ids=torch.tensor([doc_ids], device=dev), use_cache=True)
        past = pre.past_key_values
        # 必须在 query 前向之前快照：Cache 会被原地 append（transformers 5 的行为）
        k_doc = _iter_kv(past)[0][0][0].float().unsqueeze(0)   # [1, Hkv, Ldoc, dh]
        v_doc = _iter_kv(past)[0][1][0].float().unsqueeze(0)

        cap = {}

        def hook(_m, _i, out):
            cap["v"] = out[0] if isinstance(out, tuple) else out

        handle = model.model.layers[0].self_attn.register_forward_hook(hook)
        pos = torch.arange(len(doc_ids), len(doc_ids) + len(q_ids), device=dev).unsqueeze(0)
        model(
            input_ids=torch.tensor([q_ids], device=dev),
            past_key_values=copy.deepcopy(past),
            position_ids=pos,
            use_cache=False,
        )
        handle.remove()
        replay = cap["v"][0, -1].float()

        emb = model.get_input_embeddings()(torch.tensor([q_ids], device=dev))
        attn = model.model.layers[0].self_attn
        h0 = model.model.layers[0].input_layernorm(emb).float()
        q = attn.q_proj(h0.to(emb.dtype)).float().view(1, len(q_ids), H, dh).transpose(1, 2)
        k_s = attn.k_proj(h0.to(emb.dtype)).float().view(1, len(q_ids), backend.n_kv_heads, dh).transpose(1, 2)
        v_s = attn.v_proj(h0.to(emb.dtype)).float().view(1, len(q_ids), backend.n_kv_heads, dh).transpose(1, 2)

        cos, sin = build_rope_cache(dh, 1 << 17, base=rope_theta_of(model.config))
        cos, sin = cos.to(dev), sin.to(dev)
        p = torch.arange(len(doc_ids), len(doc_ids) + len(q_ids))
        c, s = cos[p].unsqueeze(0).unsqueeze(1), sin[p].unsqueeze(0).unsqueeze(1)
        q_r = apply_rope(q, c, s)
        k_s_r = apply_rope(k_s, c, s)

        def proj(o):  # [1,H,L,dh] -> o_proj -> [d]
            z = o.transpose(1, 2).reshape(1, len(q_ids), H * dh)
            return attn.o_proj(z.to(emb.dtype)).float()[0, -1]

        o_slot, _ = dense_cross_attention(q_r, k_doc, v_doc)
        o_cat, _ = dense_cross_attention(
            q_r,
            torch.cat([k_doc, k_s_r], dim=2),
            torch.cat([v_doc, v_s], dim=2),
        )

        z_slot, z_cat = proj(o_slot), proj(o_cat)
        return {
            "replay_vs_perslot_rel": round(_rel(z_slot, replay), 5),
            "replay_vs_concat_rel": round(_rel(z_cat, replay), 5),
            "perslot_vs_concat_rel": round(_rel(z_slot, z_cat), 5),
        }


# ----------------------------------------------------------------------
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
    print(f"model={args.model} layers={backend.num_layers} d={backend.d_model} kv_heads={backend.n_kv_heads} tasks={len(tasks)}")

    docs = list(dict.fromkeys(t["doc"] for t in tasks))
    doc_ids = {d: tok(d, add_special_tokens=False).input_ids for d in docs}
    print(f"docs={len(docs)} doc_tokens={[len(v) for v in doc_ids.values()]}")

    res = {a: {"correct": 0, "n": 0, "lat_ms": [], "margins": []} for a in ARMS}
    doc_kv_mb = 0.0
    eq_ctx_rep = None
    eq_slot_nodoc = None
    check_e2 = None

    for doc_i, doc in enumerate(docs):
        ids = doc_ids[doc]
        with torch.no_grad():
            pre = model(input_ids=torch.tensor([ids], device=dev), use_cache=True)
        past = pre.past_key_values
        kv_list = _iter_kv(past)
        doc_kv_mb = max(
            doc_kv_mb,
            sum(k.numel() * k.element_size() + v.numel() * v.element_size() for k, v in kv_list) / 1024**2,
        )

        kv_slot = [(k[0].detach().float(), v[0].detach().float()) for k, v in kv_list]
        meta = SlotMeta(slot_id=f"s{doc_i}", doc_id=f"d{doc_i}", content_hash=str(doc_i), n_tokens=len(ids))
        slot = DocumentSlot(meta, kv=kv_slot, pi=torch.zeros(PI_DIM))
        cos, sin = backend.rope_cache()
        reader = SlotReader(cos, sin)
        fusion = nn.ModuleList(
            [nn.Linear(backend.d_model + PI_DIM, backend.d_model, bias=False) for _ in range(backend.num_layers)]
        )
        for p_ in fusion:
            nn.init.zeros_(p_.weight)
        fusion = fusion.to(dev)

        def make_hook():
            def hook(layer, h):
                q = backend.project_q(layer, h).float()
                o = reader.read_layer(layer, q, slot)
                pi = slot.pi.to(dev).expand(h.shape[0], h.shape[1], -1)
                delta = fusion[layer](torch.cat([o, pi], dim=-1))
                return h + delta.to(h.dtype)

            return hook

        slot_hook = make_hook()

        for t in [x for x in tasks if x["doc"] == doc]:
            suffix = f"\n\n问题：{t['question']}\n答案："
            suffix_ids = tok(suffix, add_special_tokens=False).input_ids
            ctx_ids = ids + suffix_ids
            scores = {a: {} for a in ARMS}

            for ck in ("gold", "distractor"):
                cand_ids = tok(t[ck], add_special_tokens=False).input_ids

                def run_ctx():
                    with torch.no_grad():
                        return model(input_ids=torch.tensor([ctx_ids + cand_ids], device=dev), use_cache=False).logits

                logits, ms = cuda_time(run_ctx)
                scores["context"][ck] = mean_logprob(logits, ctx_ids + cand_ids, len(ctx_ids))
                res["context"]["lat_ms"].append(ms)

                pos = torch.arange(len(ids), len(ids) + len(suffix_ids) + len(cand_ids), device=dev).unsqueeze(0)

                def run_replay():
                    with torch.no_grad():
                        return model(
                            input_ids=torch.tensor([suffix_ids + cand_ids], device=dev),
                            past_key_values=copy.deepcopy(past),
                            position_ids=pos,
                            use_cache=False,
                        ).logits

                logits_r, ms = cuda_time(run_replay)
                scores["replay"][ck] = mean_logprob(logits_r, suffix_ids + cand_ids, len(suffix_ids))
                res["replay"]["lat_ms"].append(ms)
                if eq_ctx_rep is None:
                    n = min(logits.shape[1], logits_r.shape[1])
                    eq_ctx_rep = float((logits[:, -n:] - logits_r[:, -n:]).abs().max())

                with torch.no_grad():
                    logits_s, ms_s = cuda_time(lambda: backend.forward_ids(suffix_ids + cand_ids, slot_hook=slot_hook)[0])
                scores["slot"][ck] = mean_logprob(logits_s, suffix_ids + cand_ids, len(suffix_ids))
                res["slot"]["lat_ms"].append(ms_s)

                with torch.no_grad():
                    logits_n, ms_n = cuda_time(lambda: backend.forward_ids(suffix_ids + cand_ids)[0])
                scores["no_doc"][ck] = mean_logprob(logits_n, suffix_ids + cand_ids, len(suffix_ids))
                res["no_doc"]["lat_ms"].append(ms_n)

                if eq_slot_nodoc is None:
                    eq_slot_nodoc = float((logits_s - logits_n).abs().max())

            for a in ARMS:
                ok = scores[a]["gold"] > scores[a]["distractor"]
                res[a]["correct"] += int(ok)
                res[a]["margins"].append(scores[a]["gold"] - scores[a]["distractor"])
                res[a]["n"] += 1

        if check_e2 is None:
            q_ids = tok("答案：", add_special_tokens=False).input_ids
            check_e2 = layer0_check(model, backend, tok, ids, q_ids)

    summary = {}
    for a, row in res.items():
        n = max(1, row["n"])
        lat = row["lat_ms"]
        summary[a] = {
            "acc": round(row["correct"] / n, 4),
            "n": row["n"],
            "mean_margin": round(sum(row["margins"]) / n, 4),
            "lat_ms_mean": round(sum(lat) / len(lat), 2) if lat else None,
        }

    payload = {
        "model": args.model,
        "quant": "bf16",
        "layers": backend.num_layers,
        "d_model": backend.d_model,
        "kv_heads": backend.n_kv_heads,
        "head_dim": backend.head_dim,
        "n_tasks": len(tasks),
        "n_docs": len(docs),
        "doc_tokens": [len(v) for v in doc_ids.values()],
        "doc_kv_mb": round(doc_kv_mb, 2),
        "arms": summary,
        "checks": {
            "context_vs_replay_logits_maxabs": eq_ctx_rep,
            "slot_vs_nodoc_logits_maxabs": eq_slot_nodoc,
            "layer0": check_e2,
        },
        "raw_lat_ms": {a: [round(x, 2) for x in v["lat_ms"]] for a, v in res.items()},
    }
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "exp2_single_doc.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== arms ===")
    for a, v in summary.items():
        print(f"  {a:8s} acc={v['acc']:.3f} margin={v['mean_margin']:+.3f} lat={v['lat_ms_mean']} ms")
    print("\n=== checks ===")
    print(f"  context vs replay  max|Δ| = {eq_ctx_rep}")
    print(f"  slot vs no_doc     max|Δ| = {eq_slot_nodoc}")
    print(f"  layer0             = {check_e2}")
    print(f"  doc KV = {doc_kv_mb:.2f} MB")
    print(f"\nsaved -> {path}")


if __name__ == "__main__":
    main()
