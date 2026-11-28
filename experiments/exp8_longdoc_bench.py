"""N4 长文档主战场评测：Full Context vs Sparse H2O KV vs DocFA-v1 (336) vs DocFA-v2 (3.28M)。

评测维度（144 题，测试实体与训练集 100% 互斥）：
- 3 档长度：short (10 行 ~400 tok) / medium (50 行 ~1.6k tok) / long (120 行 ~3.6k tok)
- 3 档位置：head / mid / tail + unanswerable（未提及）
- 2 种年份：curr（右列） / prev（左列）
- 2 种结构：table（多节表格） / prose（多节叙述要点）

内置健全性校验：sparse_h2o(keep_ratio=1.0) 与 full_context 必须输出一致。
"""

from __future__ import annotations

import argparse
import json
import os
import math
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from transformers.cache_utils import DynamicCache

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from docfa.backends.hf import HFBackend, _iter_kv
from docfa.rope import apply_rope

import docfa_v2 as v2
from longdoc_data import SHOTS_3, SHOT_NUMBERS, LongDoc, make_eval_suite, make_prompt_plain

OUT = HERE / "results"
MODEL_DEFAULT = os.environ.get("DOCFA_MODEL", "Qwen/Qwen2.5-Coder-1.5B")
NUM_RE = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")
REFUSE_KEYWORDS = ("未提及", "没有提及", "未提供", "未列出", "无此", "不存在", "无法确定")


def parse_number(text: str) -> Optional[str]:
    m = NUM_RE.search(text.replace("，", ","))
    return m.group(0) if m else None


def numeric_equal(a: str, b: str) -> bool:
    try:
        return abs(float(a.replace(",", "")) - float(b.replace(",", ""))) < 1e-6
    except Exception:
        return False


def is_refusal(text: str) -> bool:
    head = text.strip().splitlines()[0] if text.strip() else ""
    return any(kw in head for kw in REFUSE_KEYWORDS)


def classify_longdoc(text: str, task: dict, doc: LongDoc) -> Tuple[str, Optional[str]]:
    """对单题生成文本做细粒度分类。"""
    first_line = text.strip().splitlines()[0] if text.strip() else ""
    num = parse_number(first_line)
    refuse = is_refusal(first_line)

    if not task["answerable"]:
        if refuse and num is None:
            return "correct_refusal", None
        if refuse and "未提及" in first_line:
            return "correct_refusal", num
        if num is not None:
            # 检查是否抄了文档里的某个数字
            for vals in doc.values.values():
                for v in vals.values():
                    if numeric_equal(num, f"{v:,}"):
                        return "hallucinated_doc_num", num
            return "hallucinated_other_num", num
        return "other_text", None

    # answerable
    if num is not None and numeric_equal(num, task["gold"]):
        return "gold", num
    if refuse:
        return "false_refusal", num
    if num is None:
        return "no_number", None
    if task["other_year_val"] is not None and numeric_equal(num, task["other_year_val"]):
        return "wrong_year", num
    for vals in doc.values.values():
        for v in vals.values():
            if numeric_equal(num, f"{v:,}"):
                return "other_doc_num", num
    for sn in SHOT_NUMBERS:
        if numeric_equal(num, sn):
            return "shot_or_garbled", num
    return "shot_or_garbled", num


def clone_cache(cache: DynamicCache) -> DynamicCache:
    c = DynamicCache()
    for i, (k, v) in enumerate(_iter_kv(cache)):
        c.update(k.clone(), v.clone(), i)
    return c


def prefill_and_score_h2o(
    backend: HFBackend,
    prefix_ids: List[int],
    doc_ids: List[int],
    dev: str = "cuda",
    chunk_size: int = 128,
) -> Tuple[DynamicCache, List[torch.Tensor], float]:
    """一次前向预填 [prefix + doc]，同时分块计算每层对 doc 区间 token 的精确 H2O 历史累积注意力分。"""
    model = backend.model
    cos, sin = backend._cos, backend._sin
    dh = backend.head_dim
    H = backend.d_model // dh
    H_kv = backend.n_kv_heads
    rep = H // H_kv

    full_ids = prefix_ids + doc_ids
    doc_start = len(prefix_ids)
    doc_end = len(full_ids)
    doc_len = doc_end - doc_start

    layer_scores: List[Optional[torch.Tensor]] = [None] * backend.num_layers
    handles = []

    for layer_idx in range(backend.num_layers):
        attn = model.model.layers[layer_idx].self_attn

        def hook(module, args, kwargs, output, layer_idx=layer_idx, attn=attn):
            h_in = kwargs.get("hidden_states") if kwargs else None
            if h_in is None:
                h_in = args[0]
            with torch.no_grad():
                b, L, _ = h_in.shape
                q = attn.q_proj(h_in).view(b, L, H, dh).transpose(1, 2).float()
                k = attn.k_proj(h_in).view(b, L, H_kv, dh).transpose(1, 2).float()
                c = cos[:L].unsqueeze(0).unsqueeze(1)
                s = sin[:L].unsqueeze(0).unsqueeze(1)
                q = apply_rope(q, c, s).to(torch.bfloat16)
                k = apply_rope(k, c, s).to(torch.bfloat16)
                k_rep = k.repeat_interleave(rep, dim=1)  # [1, H, L, dh]

                scores = torch.zeros(doc_len, device=h_in.device, dtype=torch.float32)
                scale = 1.0 / math.sqrt(dh)
                # H2O: 统计 doc 内所有因果 query 对 doc 内各 key 的累积注意力权重
                for i0 in range(doc_start, doc_end, chunk_size):
                    i1 = min(i0 + chunk_size, doc_end)
                    q_blk = q[:, :, i0:i1, :]  # [1, H, C, dh]
                    k_blk = k_rep[:, :, :i1, :]  # [1, H, i1, dh]
                    logits = torch.matmul(q_blk, k_blk.transpose(-1, -2)).float() * scale
                    # 因果 mask：key_pos > query_pos 置 -inf
                    q_pos = torch.arange(i0, i1, device=h_in.device).unsqueeze(1)
                    k_pos = torch.arange(0, i1, device=h_in.device).unsqueeze(0)
                    logits = logits.masked_fill((k_pos > q_pos).unsqueeze(0).unsqueeze(0), float("-inf"))
                    probs = torch.softmax(logits, dim=-1)  # [1, H, C, i1]
                    # 累加落到 doc 区间 [doc_start : i1] 上的注意力质量
                    sub = probs[0, :, :, doc_start:i1].mean(dim=0).sum(dim=0)  # [i1 - doc_start]
                    scores[: i1 - doc_start] += sub
                layer_scores[layer_idx] = scores.detach()

        handles.append(attn.register_forward_hook(hook, with_kwargs=True))

    t0 = time.perf_counter()
    try:
        with torch.no_grad():
            out = model(input_ids=torch.tensor([full_ids], device=dev), use_cache=True)
    finally:
        for h in handles:
            h.remove()
    prefill_ms = (time.perf_counter() - t0) * 1000.0
    return out.past_key_values, layer_scores, prefill_ms


def build_h2o_evicted_cache(
    full_cache: DynamicCache,
    layer_scores: List[torch.Tensor],
    doc_start: int,
    doc_len: int,
    keep_ratio: float = 0.20,
    n_sink: int = 8,
    n_recent: int = 32,
) -> DynamicCache:
    """保留全部 prefix (3-shot)，只对 doc 区间按 H2O 策略压缩到 keep_ratio（sink + recent + top-k heavy hitters）。"""
    c = DynamicCache()
    dev = layer_scores[0].device
    prefix_idx = torch.arange(0, doc_start, device=dev)

    budget = max(1, int(round(doc_len * keep_ratio)))
    if budget >= doc_len:
        doc_keep_all = torch.arange(doc_start, doc_start + doc_len, device=dev)
        keep_idx = torch.cat([prefix_idx, doc_keep_all], dim=0)
        for i, (k, v) in enumerate(_iter_kv(full_cache)):
            c.update(k[:, :, keep_idx, :].clone(), v[:, :, keep_idx, :].clone(), i)
        return c

    s_keep = min(n_sink, doc_len)
    r_keep = min(n_recent, max(0, doc_len - s_keep))
    mid_lo, mid_hi = s_keep, doc_len - r_keep
    hh_budget = max(0, budget - s_keep - r_keep)

    sink_idx = torch.arange(doc_start, doc_start + s_keep, device=dev)
    recent_idx = torch.arange(doc_start + mid_hi, doc_start + doc_len, device=dev)

    for i, (k, v) in enumerate(_iter_kv(full_cache)):
        if hh_budget > 0 and mid_hi > mid_lo:
            mid_scores = layer_scores[i][mid_lo:mid_hi]
            k_top = min(hh_budget, mid_scores.numel())
            top_rel = torch.topk(mid_scores, k=k_top, largest=True).indices
            hh_idx = torch.sort(top_rel).values + doc_start + mid_lo
            keep_idx = torch.cat([prefix_idx, sink_idx, hh_idx, recent_idx], dim=0)
        else:
            keep_idx = torch.cat([prefix_idx, sink_idx, recent_idx], dim=0)
        c.update(k[:, :, keep_idx, :].clone(), v[:, :, keep_idx, :].clone(), i)
    return c


def gen_with_cached_prefix(
    model,
    tok,
    base_cache: DynamicCache,
    orig_prefix_len: int,
    suffix_ids: List[int],
    max_new: int = 12,
    dev: str = "cuda",
) -> str:
    """在已预填（或已压缩）的 KV cache 后追加 suffix 并贪心解码，保持精确原始 RoPE position_ids。"""
    cache = clone_cache(base_cache)
    pos = torch.arange(orig_prefix_len, orig_prefix_len + len(suffix_ids), device=dev).unsqueeze(0)
    with torch.no_grad():
        out = model(
            input_ids=torch.tensor([suffix_ids], device=dev),
            past_key_values=cache,
            position_ids=pos,
            use_cache=True,
        )
    past = out.past_key_values
    nxt = int(out.logits[0, -1].argmax())
    produced = [nxt]
    cur_pos = orig_prefix_len + len(suffix_ids)

    for _ in range(max_new - 1):
        if nxt == tok.eos_token_id:
            break
        # 遇到换行且已有输出则提前停（减少无效尾随 token）
        if len(produced) >= 2 and "\n" in tok.decode([nxt], skip_special_tokens=True):
            break
        with torch.no_grad():
            out = model(
                input_ids=torch.tensor([[nxt]], device=dev),
                past_key_values=past,
                position_ids=torch.tensor([[cur_pos]], device=dev),
                use_cache=True,
            )
        past = out.past_key_values
        nxt = int(out.logits[0, -1].argmax())
        produced.append(nxt)
        cur_pos += 1
    return tok.decode(produced, skip_special_tokens=True)


def gen_plain_no_doc(model, tok, prompt: str, max_new: int = 12, dev: str = "cuda") -> str:
    ids = tok(prompt, add_special_tokens=False).input_ids
    with torch.no_grad():
        out = model.generate(
            input_ids=torch.tensor([ids], device=dev),
            max_new_tokens=max_new,
            do_sample=False,
            pad_token_id=tok.eos_token_id,
        )
    return tok.decode(out[0, len(ids) :], skip_special_tokens=True)


def gen_with_slot_hooks(
    backend: HFBackend,
    tok,
    prompt: str,
    make_hooks_fn,
    max_new: int = 12,
    dev: str = "cuda",
) -> str:
    ids = tok(prompt, add_special_tokens=False).input_ids
    seq = list(ids)
    state = {"pos": 0}
    handles = make_hooks_fn(state)
    past = None
    produced = []
    try:
        for _ in range(max_new):
            cur = seq if past is None else [seq[-1]]
            state["pos"] = 0 if past is None else len(seq) - 1
            with torch.no_grad():
                out = backend.model(input_ids=torch.tensor([cur], device=dev), past_key_values=past, use_cache=True)
            past = out.past_key_values
            nxt = int(out.logits[0, -1].argmax())
            produced.append(nxt)
            seq.append(nxt)
            if nxt == tok.eos_token_id:
                break
            if len(produced) >= 2 and "\n" in tok.decode([nxt], skip_special_tokens=True):
                break
    finally:
        for h in handles:
            h.remove()
    return tok.decode(produced, skip_special_tokens=True)


def summarize_records(records: List[dict]) -> dict:
    def _rate(sub: List[dict], key: str) -> float:
        return round(sum(1 for r in sub if r["category"] == key) / max(1, len(sub)), 4)

    ans = [r for r in records if r["answerable"]]
    unans = [r for r in records if not r["answerable"]]

    by_len = {}
    for lb in ("short", "medium", "long"):
        sub_all = [r for r in records if r["length_bucket"] == lb]
        sub_ans = [r for r in sub_all if r["answerable"]]
        sub_unans = [r for r in sub_all if not r["answerable"]]
        if not sub_all:
            continue
        by_len[lb] = {
            "n_ans": len(sub_ans),
            "ans_em": _rate(sub_ans, "gold"),
            "wrong_year_rate": _rate(sub_ans, "wrong_year"),
            "other_doc_num_rate": _rate(sub_ans, "other_doc_num"),
            "false_refusal_rate": _rate(sub_ans, "false_refusal"),
            "unans_refusal": _rate(sub_unans, "correct_refusal"),
            "head_em": _rate([r for r in sub_ans if r["pos_bucket"] == "head"], "gold"),
            "mid_em": _rate([r for r in sub_ans if r["pos_bucket"] == "mid"], "gold"),
            "tail_em": _rate([r for r in sub_ans if r["pos_bucket"] == "tail"], "gold"),
            "curr_em": _rate([r for r in sub_ans if r["year_type"] == "curr"], "gold"),
            "prev_em": _rate([r for r in sub_ans if r["year_type"] == "prev"], "gold"),
            "table_em": _rate([r for r in sub_ans if r["style"] == "table"], "gold"),
            "prose_em": _rate([r for r in sub_ans if r["style"] == "prose"], "gold"),
            "query_lat_ms": round(sum(r["lat_ms"] for r in sub_all) / len(sub_all), 1),
        }

    overall_cats = defaultdict(int)
    for r in records:
        overall_cats[r["category"]] += 1

    return {
        "n_total": len(records),
        "ans_em": _rate(ans, "gold"),
        "wrong_year_rate": _rate(ans, "wrong_year"),
        "other_doc_num_rate": _rate(ans, "other_doc_num"),
        "false_refusal_rate": _rate(ans, "false_refusal"),
        "unans_refusal": _rate(unans, "correct_refusal"),
        "overall_em": round(
            (sum(1 for r in ans if r["category"] == "gold") + sum(1 for r in unans if r["category"] == "correct_refusal"))
            / max(1, len(records)),
            4,
        ),
        "curr_em": _rate([r for r in ans if r["year_type"] == "curr"], "gold"),
        "prev_em": _rate([r for r in ans if r["year_type"] == "prev"], "gold"),
        "head_em": _rate([r for r in ans if r["pos_bucket"] == "head"], "gold"),
        "mid_em": _rate([r for r in ans if r["pos_bucket"] == "mid"], "gold"),
        "tail_em": _rate([r for r in ans if r["pos_bucket"] == "tail"], "gold"),
        "table_em": _rate([r for r in ans if r["style"] == "table"], "gold"),
        "prose_em": _rate([r for r in ans if r["style"] == "prose"], "gold"),
        "category_counts": dict(overall_cats),
        "query_lat_ms_mean": round(sum(r["lat_ms"] for r in records) / max(1, len(records)), 1),
        "by_length": by_len,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL_DEFAULT)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-new", type=int, default=12)
    ap.add_argument("--sparse-ratio", type=float, default=0.20)
    ap.add_argument("--arms", default="no_doc,full_context,sparse_h2o_20,slot_v1")
    ap.add_argument("--v1-gates", default="exp4_m1_gates_fixed.json")
    ap.add_argument("--v2-ckpt", default="docfa_v2_ckpt.pt")
    ap.add_argument("--lora-ckpt", default=None, help="可选：合并 full-context LoRA 权重后评测（如 fullctx_lora_ckpt.pt）")
    ap.add_argument("--out", default="exp8_n4_baselines.json")
    args = ap.parse_args()

    torch.manual_seed(0)
    dev = args.device
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]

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

    if args.lora_ckpt is not None:
        import exp10_train_fullctx_lora as exp10

        info_lora = exp10.merge_lora_from_ckpt(model, OUT / args.lora_ckpt, dev=dev)
        print(f"merged full-context LoRA ckpt: {args.lora_ckpt} ({info_lora['n_params']:,} params, step={info_lora['step']})")

    backend = HFBackend(model, tok, device=dev, dtype=torch.bfloat16)
    backend._cos, backend._sin = backend._cos.to(dev), backend._sin.to(dev)

    docs, tasks = make_eval_suite(seed=42)
    doc_map: Dict[str, LongDoc] = {d.doc_id: d for d in docs}
    tasks_by_doc: Dict[str, List[dict]] = defaultdict(list)
    for t in tasks:
        tasks_by_doc[t["doc_id"]].append(t)

    # 统计各档文档实际 token 数
    doc_tok_lens = {d.doc_id: len(backend.tokenize(d.text)) for d in docs}
    for lb in ("short", "medium", "long"):
        lens = [doc_tok_lens[d.doc_id] for d in docs if d.doc_id.startswith(lb)]
        print(f"length={lb:6s} docs={len(lens)} tok_min={min(lens)} tok_max={max(lens)} tok_mean={sum(lens)/len(lens):.0f}")

    # 加载可选 slot 权重
    v1_gate_mat = None
    if "slot_v1" in arms:
        gp = OUT / args.v1_gates
        v1_gate_mat = torch.tensor(json.loads(gp.read_text(encoding="utf-8"))["gates"]["matrix"], device=dev, dtype=torch.float32)

    v2_bank = None
    if "slot_v2" in arms:
        v2_bank = v2.load_v2_ckpt(OUT / args.v2_ckpt, device=dev)
        print(f"loaded DocFA-v2 ckpt: {args.v2_ckpt} ({v2_bank.num_parameters():,} params)")

    prefix_str = SHOTS_3 + "文档：\n"
    prefix_ids = tok(prefix_str, add_special_tokens=False).input_ids

    # 健全性自检：验证 sparse_h2o(keep_ratio=1.0) == full_context
    if any(a.startswith("sparse_h2o") or a == "full_context" for a in arms):
        d0 = docs[0]
        d0_ids = tok(d0.text, add_special_tokens=False).input_ids
        t0_task = tasks_by_doc[d0.doc_id][0]
        suf_ids = tok("\n\n问题：" + t0_task["question"] + "\n答案：", add_special_tokens=False).input_ids
        fc, sc, _ = prefill_and_score_h2o(backend, prefix_ids, d0_ids, dev=dev)
        c100 = build_h2o_evicted_cache(fc, sc, len(prefix_ids), len(d0_ids), keep_ratio=1.0)
        o_full = gen_with_cached_prefix(model, tok, fc, len(prefix_ids) + len(d0_ids), suf_ids, args.max_new, dev)
        o_c100 = gen_with_cached_prefix(model, tok, c100, len(prefix_ids) + len(d0_ids), suf_ids, args.max_new, dev)
        o_raw = gen_plain_no_doc(model, tok, make_prompt_plain(d0.text, t0_task["question"], True), args.max_new, dev)
        print(f"[sanity] full_cached={o_full.strip()!r} h2o_100={o_c100.strip()!r} raw={o_raw.strip()!r}")
        assert o_full == o_c100, f"H2O keep=1.0 mismatch: {o_full!r} vs {o_c100!r}"
        del fc, sc, c100
        torch.cuda.empty_cache()

    arm_records: Dict[str, List[dict]] = {a: [] for a in arms}
    arm_doc_encode_ms: Dict[str, Dict[str, List[float]]] = {a: defaultdict(list) for a in arms}

    # 按文档循环以复用每篇文档的 prefill/slot KV，同时控制 8GB 显存峰值
    for d in docs:
        d_tasks = tasks_by_doc[d.doc_id]
        lb = d_tasks[0]["length_bucket"]
        d_ids = tok(d.text, add_special_tokens=False).input_ids

        # 1. no_doc
        if "no_doc" in arms:
            for t in d_tasks:
                prompt = make_prompt_plain(None, t["question"], use_shots=True)
                t0 = time.perf_counter()
                out_text = gen_plain_no_doc(model, tok, prompt, args.max_new, dev)
                dt = (time.perf_counter() - t0) * 1000.0
                cat, num = classify_longdoc(out_text, t, d)
                arm_records["no_doc"].append({**t, "out": out_text.strip(), "num": num, "category": cat, "lat_ms": round(dt, 1)})

        # 2. full_context / sparse_h2o
        need_ctx = "full_context" in arms or any(a.startswith("sparse_h2o") for a in arms)
        if need_ctx:
            full_cache, h2o_scores, prefill_ms = prefill_and_score_h2o(backend, prefix_ids, d_ids, dev=dev)
            orig_len = len(prefix_ids) + len(d_ids)

            if "full_context" in arms:
                arm_doc_encode_ms["full_context"][lb].append(prefill_ms)
                for t in d_tasks:
                    suf_ids = tok("\n\n问题：" + t["question"] + "\n答案：", add_special_tokens=False).input_ids
                    t0 = time.perf_counter()
                    out_text = gen_with_cached_prefix(model, tok, full_cache, orig_len, suf_ids, args.max_new, dev)
                    dt = (time.perf_counter() - t0) * 1000.0
                    cat, num = classify_longdoc(out_text, t, d)
                    arm_records["full_context"].append({**t, "out": out_text.strip(), "num": num, "category": cat, "lat_ms": round(dt, 1)})

            for a in arms:
                if a.startswith("sparse_h2o"):
                    ratio = args.sparse_ratio
                    m_r = re.search(r"(\d+)$", a)
                    if m_r:
                        ratio = int(m_r.group(1)) / 100.0
                    ev_cache = build_h2o_evicted_cache(full_cache, h2o_scores, len(prefix_ids), len(d_ids), keep_ratio=ratio)
                    arm_doc_encode_ms[a][lb].append(prefill_ms)
                    for t in d_tasks:
                        suf_ids = tok("\n\n问题：" + t["question"] + "\n答案：", add_special_tokens=False).input_ids
                        t0 = time.perf_counter()
                        out_text = gen_with_cached_prefix(model, tok, ev_cache, orig_len, suf_ids, args.max_new, dev)
                        dt = (time.perf_counter() - t0) * 1000.0
                        cat, num = classify_longdoc(out_text, t, d)
                        arm_records[a].append({**t, "out": out_text.strip(), "num": num, "category": cat, "lat_ms": round(dt, 1)})
                    del ev_cache

            del full_cache, h2o_scores
            torch.cuda.empty_cache()

        # 3. slot_v1 / slot_v2（共享同一份冻结基座编码的文档 KV）
        need_slot = ("slot_v1" in arms) or ("slot_v2" in arms)
        if need_slot:
            t0 = time.perf_counter()
            kv_gpu, n_doc_tok = v2.encode_doc_kv_bf16(backend, d.text, dev=dev, store_device=dev)
            enc_ms = (time.perf_counter() - t0) * 1000.0

            if "slot_v1" in arms:
                arm_doc_encode_ms["slot_v1"][lb].append(enc_ms)
                for t in d_tasks:
                    prompt = make_prompt_plain(None, t["question"], use_shots=True)
                    t0 = time.perf_counter()
                    out_text = gen_with_slot_hooks(
                        backend,
                        tok,
                        prompt,
                        lambda st, kv=kv_gpu, nd=n_doc_tok: v2.make_v1_sdpa_hooks(
                            backend, kv, nd, backend._cos, backend._sin, v1_gate_mat, pos_state=st
                        ),
                        args.max_new,
                        dev,
                    )
                    dt = (time.perf_counter() - t0) * 1000.0
                    cat, num = classify_longdoc(out_text, t, d)
                    arm_records["slot_v1"].append({**t, "out": out_text.strip(), "num": num, "category": cat, "lat_ms": round(dt, 1)})

            if "slot_v2" in arms:
                arm_doc_encode_ms["slot_v2"][lb].append(enc_ms)
                for t in d_tasks:
                    prompt = make_prompt_plain(None, t["question"], use_shots=True)
                    t0 = time.perf_counter()
                    out_text = gen_with_slot_hooks(
                        backend,
                        tok,
                        prompt,
                        lambda st, kv=kv_gpu, nd=n_doc_tok: v2.make_v2_hooks(
                            backend, kv, nd, backend._cos, backend._sin, v2_bank, pos_state=st
                        ),
                        args.max_new,
                        dev,
                    )
                    dt = (time.perf_counter() - t0) * 1000.0
                    cat, num = classify_longdoc(out_text, t, d)
                    arm_records["slot_v2"].append({**t, "out": out_text.strip(), "num": num, "category": cat, "lat_ms": round(dt, 1)})

            del kv_gpu
            torch.cuda.empty_cache()

    results = {}
    print("\n=== N4 LONG-DOC SUMMARY ===")
    for a in arms:
        summary = summarize_records(arm_records[a])
        summary["doc_encode_ms_by_length"] = {
            lb: round(sum(vals) / len(vals), 1) for lb, vals in arm_doc_encode_ms[a].items() if vals
        }
        summary["records"] = arm_records[a]
        results[a] = summary
        bl = summary["by_length"]
        print(
            f"{a:15s} | overall={summary['overall_em']:.3f} ans={summary['ans_em']:.3f} "
            f"(curr={summary['curr_em']:.3f} prev={summary['prev_em']:.3f}) "
            f"unans_ref={summary['unans_refusal']:.3f} | "
            f"S={bl['short']['ans_em']:.3f} M={bl['medium']['ans_em']:.3f} L={bl['long']['ans_em']:.3f} "
            f"(L: H={bl['long']['head_em']:.2f} M={bl['long']['mid_em']:.2f} T={bl['long']['tail_em']:.2f}) | "
            f"q_lat={summary['query_lat_ms_mean']}ms"
        )

    out_path = OUT / args.out
    payload = {
        "model": args.model,
        "lora_ckpt": args.lora_ckpt,
        "n_docs": len(docs),
        "n_tasks": len(tasks),
        "doc_tok_lens": doc_tok_lens,
        "arms": results,
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nsaved -> {out_path}")


if __name__ == "__main__":
    main()
