"""exp11：Route C —— 独立文档编码 KV + 可插拔 LSE 融合（BlockAttention / TurboRAG 路线）。

严格满足三条不变量：
- I1（冻结零影响）：未选中的文档不拼入融合（g=0），逐位等价于从未存在；
- I2（编码独立不可变）：每篇文档单独前向一次（位置 0..L_doc-1），与前缀、其他文档、历史对话完全无关；
- I3（全量稠密零稀疏）：文档全部 token 参与精确 softmax，零剪枝。

内置数学等价断言（PC.1）：
  显式分块 LSE 合并（不旋转 K，分别对 P/D/Q 算 (O_s, LSE_s) 后合并）
  ≡ 对独立缓存 K_D 施加 RoPE 常偏移 R(offset) 后拼入 DynamicCache 做原生 SDPA。

评测两组主任务（均零额外训练）：
  Part 1：N0 跨文档 60 题（fixed）—— lse_A / lse_AB（未训练基座），验证是否彻底治愈 Route A 双槽崩塌（0.000）；
  Part 2：N4 长文档 144 题（100% 未见实体，短 490 / 中 2.1k / 长 4.9k tok）——
          lse_base（未训练基座）与 lse_lora_transfer（直接复用 N4-Fair 的 fullctx_lora_step400.pt），
          直接量化独立编码的前缀缺口，并对照 full_context / full_context_lora / slot_v2 / sparse_h2o_20。

结果写入 results/exp11_route_c_lse.json。
"""

from __future__ import annotations

import argparse
import json
import os
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import torch
from transformers.cache_utils import DynamicCache

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from docfa.backends.hf import HFBackend, _iter_kv
from docfa.rope import apply_rope

import exp7_m2_freegen as exp7
import exp8_longdoc_bench as exp8
import exp10_train_fullctx_lora as exp10
from longdoc_data import SHOTS_3, LongDoc, make_eval_suite

OUT = HERE / "results"
MODEL_DEFAULT = os.environ.get("DOCFA_MODEL", "Qwen/Qwen2.5-Coder-1.5B")


def encode_block_standalone(model, ids: List[int], dev: str = "cuda") -> Tuple[List[Tuple[torch.Tensor, torch.Tensor]], float]:
    """独立编码一个文本块（内部位置 0..L-1），返回逐层 bf16 (K, V) 与编码耗时(ms)。"""
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model(input_ids=torch.tensor([ids], device=dev), use_cache=True)
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) * 1000.0
    kv = [(k.detach().clone(), v.detach().clone()) for k, v in _iter_kv(out.past_key_values)]
    return kv, dt


def plug_blocks_lse_cache(
    blocks_kv: Sequence[List[Tuple[torch.Tensor, torch.Tensor]]],
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[DynamicCache, int, float]:
    """将多个独立编码的 KV 块按顺序施加 RoPE 常偏移 R(offset) 拼成精确 LSE 等价 DynamicCache。"""
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    cache = DynamicCache()
    n_layers = len(blocks_kv[0])
    lengths = [b[0][0].shape[2] for b in blocks_kv]

    offsets = []
    cur = 0
    for L in lengths:
        offsets.append(cur)
        cur += L
    total_len = cur

    # 预取每个块的常偏移旋转因子 [1, 1, 1, dh]
    shifts = []
    for off in offsets:
        if off == 0:
            shifts.append(None)
        else:
            shifts.append((cos[off].view(1, 1, 1, -1), sin[off].view(1, 1, 1, -1)))

    for layer_idx in range(n_layers):
        ks, vs = [], []
        for blk_kv, sh in zip(blocks_kv, shifts):
            k, v = blk_kv[layer_idx]
            if sh is not None:
                c, s = sh
                k = apply_rope(k.float(), c, s).to(k.dtype)
            ks.append(k)
            vs.append(v)
        cache.update(torch.cat(ks, dim=2), torch.cat(vs, dim=2), layer_idx)

    torch.cuda.synchronize()
    shift_ms = (time.perf_counter() - t0) * 1000.0
    return cache, total_len, shift_ms


def verify_lse_vs_rerotate_layer0(model, backend: HFBackend, p_ids: List[int], d_ids: List[int], q_ids: List[int], dev: str = "cuda") -> float:
    """PC.1 数学等价校验：层 0 显式分块 LSE 合并（不旋转 K） vs RoPE 偏移拼入缓存。"""
    cos, sin = backend._cos, backend._sin
    dh = backend.head_dim
    H = backend.d_model // dh
    rep = H // backend.n_kv_heads
    L_p, L_d, L_q = len(p_ids), len(d_ids), len(q_ids)

    kv_p, _ = encode_block_standalone(model, p_ids, dev)
    kv_d, _ = encode_block_standalone(model, d_ids, dev)

    # 路径 1：偏移重旋转拼入 DynamicCache，捕获第 0 层 self_attn 输出
    cache, total_len, _ = plug_blocks_lse_cache([kv_p, kv_d], cos, sin)
    cap = {}

    def hook(_m, _args, _kwargs, out):
        cap["v"] = out[0] if isinstance(out, tuple) else out

    h = model.model.layers[0].self_attn.register_forward_hook(hook, with_kwargs=True)
    pos_q = torch.arange(total_len, total_len + L_q, device=dev).unsqueeze(0)
    with torch.no_grad():
        model(input_ids=torch.tensor([q_ids], device=dev), past_key_values=cache, position_ids=pos_q, use_cache=False)
    h.remove()
    out_rerot = cap["v"][0, -1].float()

    # 路径 2：显式分块 LSE 合并（不旋转 K_d！仅旋转 q 到各块相对锚点，分别算 O_s 与 LSE_s 再合并）
    with torch.no_grad():
        emb = model.get_input_embeddings()(torch.tensor([q_ids], device=dev))
        attn = model.model.layers[0].self_attn
        h0 = model.model.layers[0].input_layernorm(emb)
        q_raw = attn.q_proj(h0).float().view(1, L_q, H, dh).transpose(1, 2)
        k_q = attn.k_proj(h0).float().view(1, L_q, backend.n_kv_heads, dh).transpose(1, 2)
        v_q = attn.v_proj(h0).float().view(1, L_q, backend.n_kv_heads, dh).transpose(1, 2)

        # 仅核对最后一个 query token（index = L_q - 1，其逻辑位置为 L_p + L_d + L_q - 1）
        q_last_raw = q_raw[:, :, -1:, :]  # [1, H, 1, dh]
        scale = 1.0 / math.sqrt(dh)

        def block_o_lse(q_rel_pos: int, k_blk: torch.Tensor, v_blk: torch.Tensor):
            c = cos[q_rel_pos].view(1, 1, 1, dh)
            s = sin[q_rel_pos].view(1, 1, 1, dh)
            qr = apply_rope(q_last_raw, c, s)
            kr = k_blk.float().repeat_interleave(rep, dim=1)
            vr = v_blk.float().repeat_interleave(rep, dim=1)
            logits = torch.matmul(qr, kr.transpose(-1, -2)) * scale  # [1, H, 1, L_blk]
            lse = torch.logsumexp(logits, dim=-1, keepdim=True)      # [1, H, 1, 1]
            probs = torch.softmax(logits, dim=-1)
            o = torch.matmul(probs, vr)                              # [1, H, 1, dh]
            return o, lse

        # 块 P（相对位置 L_p + L_d + L_q - 1）
        o_p, lse_p = block_o_lse(L_p + L_d + L_q - 1, kv_p[0][0], kv_p[0][1])
        # 块 D（K_d 完全不动，仍处于 0..L_d-1；q 旋转到相对位置 L_d + L_q - 1！）
        o_d, lse_d = block_o_lse(L_d + L_q - 1, kv_d[0][0], kv_d[0][1])
        # 块 Q（自身因果位置 0..L_q-1，相对偏移 0）
        pos_self = torch.arange(0, L_q, device=dev)
        k_q_r = apply_rope(k_q, cos[pos_self].unsqueeze(0).unsqueeze(1), sin[pos_self].unsqueeze(0).unsqueeze(1))
        o_q, lse_q = block_o_lse(L_q - 1, k_q_r, v_q)

        # 精确 LSE 合并（门控全 1）
        m = torch.maximum(torch.maximum(lse_p, lse_d), lse_q)
        wp = torch.exp(lse_p - m)
        wd = torch.exp(lse_d - m)
        wq = torch.exp(lse_q - m)
        o_lse = (wp * o_p + wd * o_d + wq * o_q) / (wp + wd + wq)
        z = o_lse.transpose(1, 2).reshape(1, 1, H * dh)
        out_lse = attn.o_proj(z.to(emb.dtype)).float()[0, 0]

    rel_err = float((out_lse - out_rerot).norm() / out_rerot.norm().clamp_min(1e-12))
    return rel_err


def run_n0_multidoc(model, tok, backend: HFBackend, max_new: int = 10, dev: str = "cuda") -> dict:
    """Part 1：N0 跨文档 60 题（fixed），评测未训练 Route C 的 lse_A 与 lse_AB。"""
    cos, sin = backend._cos, backend._sin
    pairs = exp7.build_pairs(20, seed=11, question_style="fixed")
    prefix_ids = tok(exp7.SHOTS_FIXED + "文档：\n", add_special_tokens=False).input_ids
    kv_prefix, _ = encode_block_standalone(model, prefix_ids, dev)

    # 独立编码全部 A/B 文档（彼此完全独立，也不含 SHOTS 前缀）
    kv_a_map, kv_b_map = {}, {}
    for i, p in enumerate(pairs):
        ids_a = tok(p.text_a + "\n\n", add_special_tokens=False).input_ids
        ids_b = tok(p.text_b + "\n\n", add_special_tokens=False).input_ids
        kv_a_map[i], _ = encode_block_standalone(model, ids_a, dev)
        kv_b_map[i], _ = encode_block_standalone(model, ids_b, dev)

    tasks = []
    for p_idx, p in enumerate(pairs):
        for it in p.items:
            tasks.append(
                {
                    "pair_idx": p_idx,
                    "pair": p,
                    "item": it,
                    "question": exp7.format_question(p.company_a, p.year, it, p.unit, question_style="fixed"),
                    "gold": f"{p.va[it][p.year]:,}",
                    "b_same_year": f"{p.vb[it][p.year]:,}",
                    "a_prev_year": f"{p.va[it][p.year - 1]:,}",
                    "b_prev_year": f"{p.vb[it][p.year - 1]:,}",
                }
            )

    coarse_keys = ("gold", "b_same_year", "prev_year", "other_number", "no_number")
    out_arms = {}
    for arm in ("lse_A", "lse_AB"):
        coarse_counts = {k: 0 for k in coarse_keys}
        fine_counts = defaultdict(int)
        lats, shift_ms_list, records = [], [], []

        for p_idx, p in enumerate(pairs):
            blks = [kv_prefix, kv_a_map[p_idx]] if arm == "lse_A" else [kv_prefix, kv_a_map[p_idx], kv_b_map[p_idx]]
            cache, total_len, sh_ms = plug_blocks_lse_cache(blks, cos, sin)
            shift_ms_list.append(sh_ms)

            for t in [x for x in tasks if x["pair_idx"] == p_idx]:
                suf_ids = tok("问题：" + t["question"] + "\n答案：", add_special_tokens=False).input_ids
                t0 = time.perf_counter()
                text = exp8.gen_with_cached_prefix(model, tok, cache, total_len, suf_ids, max_new=max_new, dev=dev)
                dt = (time.perf_counter() - t0) * 1000.0
                lats.append(dt)
                num = exp7.parse_number(text)
                coarse, fine = exp7.classify_output(num, p, t["item"])
                coarse_counts[coarse] += 1
                fine_counts[fine] += 1
                records.append(
                    {
                        "pair_idx": p_idx,
                        "q": t["question"],
                        "gold": t["gold"],
                        "b_same_year": t["b_same_year"],
                        "out": text.strip(),
                        "num": num,
                        "category": coarse,
                        "fine_category": fine,
                        "lat_ms": round(dt, 1),
                    }
                )
            del cache

        n = len(tasks)
        breakdown = {k: round(coarse_counts[k] / n, 4) for k in coarse_keys}
        out_arms[arm] = {
            "em": breakdown["gold"],
            "b_same_year_rate": breakdown["b_same_year"],
            "prev_year_rate": breakdown["prev_year"],
            "other_number_rate": breakdown["other_number"],
            "no_number_rate": breakdown["no_number"],
            "breakdown_counts": coarse_counts,
            "fine_counts": dict(fine_counts),
            "shift_ms_mean": round(sum(shift_ms_list) / len(shift_ms_list), 2),
            "lat_ms_mean": round(sum(lats) / len(lats), 1),
            "records": records,
        }
        print(
            f"[N0-60] {arm:8s} gold={breakdown['gold']:.3f} b_curr={breakdown['b_same_year']:.3f} "
            f"prev={breakdown['prev_year']:.3f} other={breakdown['other_number']:.3f} "
            f"shift={out_arms[arm]['shift_ms_mean']}ms lat={out_arms[arm]['lat_ms_mean']}ms"
        )
    return out_arms


def run_n4_longdoc(model, tok, backend: HFBackend, docs: List[LongDoc], tasks: List[dict], arm_name: str, max_new: int = 12, dev: str = "cuda") -> dict:
    """Part 2：N4 长文档 144 题（短 490 / 中 2.1k / 长 4.9k tok），独立编码前缀与文档 + LSE 融合。"""
    cos, sin = backend._cos, backend._sin
    tasks_by_doc = defaultdict(list)
    for t in tasks:
        tasks_by_doc[t["doc_id"]].append(t)

    prefix_ids = tok(SHOTS_3 + "文档：\n", add_special_tokens=False).input_ids
    kv_prefix, _ = encode_block_standalone(model, prefix_ids, dev)

    records = []
    enc_ms_by_len = defaultdict(list)
    shift_ms_by_len = defaultdict(list)

    for d in docs:
        d_tasks = tasks_by_doc[d.doc_id]
        lb = d_tasks[0]["length_bucket"]
        d_ids = tok(d.text, add_special_tokens=False).input_ids

        # 独立编码文档（位置 0..L_doc-1，不看 SHOTS_3）
        kv_doc, enc_ms = encode_block_standalone(model, d_ids, dev)
        enc_ms_by_len[lb].append(enc_ms)

        # 通过 RoPE 常偏移把文档块 LSE 接入前缀之后
        cache, total_len, sh_ms = plug_blocks_lse_cache([kv_prefix, kv_doc], cos, sin)
        shift_ms_by_len[lb].append(sh_ms)

        for t in d_tasks:
            suf_ids = tok("\n\n问题：" + t["question"] + "\n答案：", add_special_tokens=False).input_ids
            t0 = time.perf_counter()
            out_text = exp8.gen_with_cached_prefix(model, tok, cache, total_len, suf_ids, max_new=max_new, dev=dev)
            dt = (time.perf_counter() - t0) * 1000.0
            cat, num = exp8.classify_longdoc(out_text, t, d)
            records.append({**t, "out": out_text.strip(), "num": num, "category": cat, "lat_ms": round(dt, 1)})

        del kv_doc, cache
        torch.cuda.empty_cache()

    summary = exp8.summarize_records(records)
    summary["doc_encode_ms_by_length"] = {lb: round(sum(v) / len(v), 1) for lb, v in enc_ms_by_len.items()}
    summary["shift_ms_by_length"] = {lb: round(sum(v) / len(v), 2) for lb, v in shift_ms_by_len.items()}
    summary["records"] = records

    bl = summary["by_length"]
    print(
        f"[N4-144] {arm_name:18s} | overall={summary['overall_em']:.3f} ans={summary['ans_em']:.3f} "
        f"(curr={summary['curr_em']:.3f} prev={summary['prev_em']:.3f}) unans_ref={summary['unans_refusal']:.3f} | "
        f"S={bl['short']['ans_em']:.3f} M={bl['medium']['ans_em']:.3f} L={bl['long']['ans_em']:.3f} "
        f"(L: H={bl['long']['head_em']:.2f} M={bl['long']['mid_em']:.2f} T={bl['long']['tail_em']:.2f}) | "
        f"shift_L={summary['shift_ms_by_length'].get('long')}ms q_lat={summary['query_lat_ms_mean']}ms"
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL_DEFAULT)
    ap.add_argument("--lora-ckpt", default="fullctx_lora_step400.pt")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="exp11_route_c_lse.json")
    args = ap.parse_args()

    torch.manual_seed(0)
    dev = args.device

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

    backend = HFBackend(model, tok, device=dev, dtype=torch.bfloat16)
    backend._cos, backend._sin = backend._cos.to(dev), backend._sin.to(dev)

    # PC.1 数学等价性校验
    docs, tasks = make_eval_suite(seed=42)
    p_ids = tok(SHOTS_3 + "文档：\n", add_special_tokens=False).input_ids
    d_ids = tok(docs[0].text, add_special_tokens=False).input_ids
    q_ids = tok("\n\n问题：" + tasks[0]["question"] + "\n答案：", add_special_tokens=False).input_ids
    rel_err = verify_lse_vs_rerotate_layer0(model, backend, p_ids, d_ids, q_ids, dev)
    print(f"[PC.1 sanity] layer0 explicit_chunked_LSE vs rerotated_cache rel_err = {rel_err:.6f}")
    assert rel_err < 1e-2, f"LSE equivalence failed: {rel_err}"

    # Part 1：未训练基座在 N0 跨文档 60 题上的 lse_A / lse_AB
    n0_base = run_n0_multidoc(model, tok, backend, max_new=10, dev=dev)

    # Part 2A：未训练基座在 N4 长文档 144 题上的 lse_base
    n4_lse_base = run_n4_longdoc(model, tok, backend, docs, tasks, "lse_base", max_new=12, dev=dev)

    # Part 2B：合并已有 N4-Fair fullctx_lora_step400.pt（零重训）测试 lse_lora_transfer + N0 lse_A/lse_AB
    info_lora = exp10.merge_lora_from_ckpt(model, OUT / args.lora_ckpt, dev=dev)
    print(f"\nmerged {args.lora_ckpt} ({info_lora['n_params']:,} params, step={info_lora['step']}) for transfer test")
    n4_lse_lora = run_n4_longdoc(model, tok, backend, docs, tasks, "lse_lora_transfer", max_new=12, dev=dev)

    payload = {
        "model": args.model,
        "lora_ckpt": args.lora_ckpt,
        "pc1_layer0_lse_vs_rerotate_rel_err": round(rel_err, 6),
        "n0_multidoc_base": n0_base,
        "n4_longdoc": {
            "lse_base": n4_lse_base,
            "lse_lora_transfer": n4_lse_lora,
        },
    }
    out_path = OUT / args.out
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nsaved -> {out_path}")


if __name__ == "__main__":
    main()
