"""exp13：上下文节省 vs 精确输出联合对照实验（同一模型权重，零训练偏差）。

两个真实省上下文主战场：
  实验 A（多文档库扩展）：N ∈ {1, 2, 4, 8} 篇 ~2.1k tok 未见实体中长文档（文档库总长 2.1k ~ 16.8k tok）。
    对比 Full-Context（全部 N 篇入上下文） vs Sparse-H2O-20（20% KV 压缩） vs DocFA-LSE（按需只插命中 1 篇，其余 g=0 拔除）。
    实测指标：活跃上下文 token 数、上下文节省率(%)、活跃 GPU KV 显存(MB)、单题总耗时(ms)、精确 EM 准确率。

  实验 B（20 轮多轮对话冻结与召回）：每组会话含 1 篇 ~4.9k tok 未见实体长文档，第 1 轮与第 15 轮提问长文档精确数字，
    其余 18 轮为无关日常/业务问答。
    对比 Full-Context（文档全程常驻 20 轮 KV） vs DocFA-LSE（第 1、15 轮插入，其余 18 轮 g=0 拔除）。
    实测指标：20 轮累计上下文 token、平均活跃 KV 显存(MB)、上下文节省率(%)、20 轮总耗时(s)、第 1 轮与第 15 轮召回 EM。

结果写 results/exp13_context_savings.json。
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from transformers.cache_utils import DynamicCache

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from docfa.backends.hf import HFBackend, _iter_kv
import exp8_longdoc_bench as exp8
import exp10_train_fullctx_lora as exp10
import exp11_route_c_lse as exp11
from longdoc_data import EVAL_Q_TEMPLATE, SHOTS_3, LongDoc, make_eval_suite, make_longdoc

OUT = HERE / "results"
MODEL_DEFAULT = os.environ.get("DOCFA_MODEL", "Qwen/Qwen2.5-Coder-1.5B")

# 18 轮无关日常/技术对话（供实验 B 在第 2~14、16~20 轮模拟真实多轮会话上下文增长）
FILLER_TURNS = [
    ("请用一句话说明什么是现金流量表。", "现金流量表反映企业在一定会计期间内现金及现金等价物的流入与流出情况。"),
    ("毛利率的计算公式是什么？", "毛利率等于（营业收入减去营业成本）除以营业收入。"),
    ("资产负债表的基本恒等式是什么？", "资产等于负债加上所有者权益。"),
    ("研发费用资本化和费用化有什么区别？", "费用化直接计入当期损益，资本化则计入无形资产并在未来摊销。"),
    ("什么是应收账款周转率？", "应收账款周转率衡量企业在一定时期内应收账款转化为现金的平均次数。"),
    ("EBITDA 代表什么含义？", "EBITDA 指息税折旧摊销前利润，用于衡量企业核心经营盈利能力。"),
    ("存货周转天数越短通常说明什么？", "存货周转天数越短，通常说明企业存货变现速度越快、运营效率越高。"),
    ("什么是商誉减值？", "当被并购资产组的可收回金额低于其账面价值时，需要对商誉计提减值损失。"),
    ("营业利润和净利润的主要差异在哪里？", "净利润是在营业利润基础上加减营业外收支并扣除所得税费用后的结果。"),
    ("什么是自由现金流？", "自由现金流等于经营活动产生的现金流量净额减去资本性支出。"),
    ("流动比率一般用来评估什么风险？", "流动比率用于评估企业短期偿债能力和流动性风险。"),
    ("资本开支通常记在财务报表的哪一部分？", "资本开支主要体现在现金流量表的投资活动现金流出项目中。"),
    ("什么是同口径同比增速？", "同口径同比增速指在相同统计范围和会计准则下，本期与上年同期的增长百分比。"),
    ("财务附注的作用是什么？", "财务附注对主表项目的构成、会计政策及重大事项进行补充说明与披露。"),
    ("资产负债率过高可能带来什么影响？", "资产负债率过高意味着财务杠杆较大，企业面临更高的偿债与利息负担风险。"),
    ("什么是经营性现金流净额？", "经营性现金流净额是企业主营业务现金流入减去现金流出后的净值。"),
    ("折旧和摊销会影响现金流吗？", "折旧与摊销属于非现金费用，不直接产生当期现金流出，但影响税前利润。"),
    ("如何理解归母净利润？", "归母净利润指合并报表中归属于母公司所有者的净利润，剔除了少数股东损益。"),
]


def kv_cache_mb(cache: DynamicCache) -> float:
    return sum(k.numel() * k.element_size() + v.numel() * v.element_size() for k, v in _iter_kv(cache)) / (1024.0 ** 2)


def kv_list_mb(kv_list) -> float:
    return sum(k.numel() * k.element_size() + v.numel() * v.element_size() for k, v in kv_list) / (1024.0 ** 2)


def prefill_cache_fast(model, ids: List[int], dev: str = "cuda") -> Tuple[DynamicCache, float]:
    """用 logits_to_keep=1 快速预填长序列，避免 17k×152k logits OOM。"""
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model(input_ids=torch.tensor([ids], device=dev), use_cache=True, logits_to_keep=1)
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) * 1000.0
    return out.past_key_values, dt


def gen_from_cache_fast(model, tok, base_cache: DynamicCache, orig_len: int, suf_ids: List[int], max_new: int = 12, dev: str = "cuda") -> Tuple[str, float]:
    """克隆缓存并贪心解码（全程 logits_to_keep=1），返回 (生成文本, 解码耗时ms)。"""
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    cache = exp8.clone_cache(base_cache)
    pos = torch.arange(orig_len, orig_len + len(suf_ids), device=dev).unsqueeze(0)
    with torch.no_grad():
        out = model(
            input_ids=torch.tensor([suf_ids], device=dev),
            past_key_values=cache,
            position_ids=pos,
            use_cache=True,
            logits_to_keep=1,
        )
    past = out.past_key_values
    nxt = int(out.logits[0, -1].argmax())
    produced = [nxt]
    cur_pos = orig_len + len(suf_ids)
    for _ in range(max_new - 1):
        if nxt == tok.eos_token_id:
            break
        if len(produced) >= 2 and "\n" in tok.decode([nxt], skip_special_tokens=True):
            break
        with torch.no_grad():
            out = model(
                input_ids=torch.tensor([[nxt]], device=dev),
                past_key_values=past,
                position_ids=torch.tensor([[cur_pos]], device=dev),
                use_cache=True,
                logits_to_keep=1,
            )
        past = out.past_key_values
        nxt = int(out.logits[0, -1].argmax())
        produced.append(nxt)
        cur_pos += 1
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) * 1000.0
    del cache, past, out
    return tok.decode(produced, skip_special_tokens=True), dt


def run_benchmark_a(model, tok, backend: HFBackend, dev: str = "cuda") -> dict:
    """实验 A：多文档库扩展 N ∈ {1, 2, 4, 8}（每篇 50 行 ~2,100 tok 未见实体文档）。"""
    cos, sin = backend._cos, backend._sin
    rng = random.Random(2026)

    # 生成 8 篇完全未见测试实体的 50 行中长文档（确保公司名互不重复）
    lib_docs: List[LongDoc] = []
    seen_comp = set()
    while len(lib_docs) < 8:
        d = make_longdoc(rng, n_rows=50, style="table", split="test", doc_id=f"lib_{len(lib_docs)}")
        if d.company not in seen_comp:
            seen_comp.add(d.company)
            lib_docs.append(d)

    prefix_ids = tok(SHOTS_3 + "文档：\n", add_special_tokens=False).input_ids
    kv_prefix, _ = exp11.encode_block_standalone(model, prefix_ids, dev)

    # DocFA-LSE 离线独立编码全部 8 篇（仅做一次，暂存 CPU 模拟冻结态）
    doc_ids_list = [tok(d.text + "\n\n", add_special_tokens=False).input_ids for d in lib_docs]
    doc_tok_lens = [len(x) for x in doc_ids_list]
    kv_cpu_lib = []
    enc_ms_list = []
    for ids in doc_ids_list:
        kv_g, dt = exp11.encode_block_standalone(model, ids, dev)
        enc_ms_list.append(dt)
        kv_cpu_lib.append([(k.cpu(), v.cpu()) for k, v in kv_g])
        del kv_g
    torch.cuda.empty_cache()
    print(f"\n=== BENCHMARK A: Multi-Doc Library (8 docs, tok_mean={sum(doc_tok_lens)/len(doc_tok_lens):.0f}, enc_mean={sum(enc_ms_list)/len(enc_ms_list):.1f}ms) ===")

    # 为每个 N 构造 16 道题（均匀覆盖库中各篇文档：每篇出 2~16 题，覆盖头/中/尾与当年/上一年）
    def build_queries_for_n(n_docs: int) -> List[dict]:
        qs = []
        r = random.Random(300 + n_docs)
        for q_i in range(16):
            d_idx = q_i % n_docs
            d = lib_docs[d_idx]
            # 轮换头/中/尾行与当年/上一年
            zone = (q_i // n_docs) % 3
            row_idx = [r.randrange(0, 10), r.randrange(20, 30), r.randrange(40, 50)][zone]
            key = d.rows_order[row_idx]
            year_type = "curr" if q_i % 2 == 0 else "prev"
            q_year = d.year if year_type == "curr" else d.year - 1
            other_year = d.year - 1 if year_type == "curr" else d.year
            q = EVAL_Q_TEMPLATE.format(company=d.company, q_year=q_year, key=key, unit=d.unit)
            qs.append(
                {
                    "doc_idx": d_idx,
                    "doc": d,
                    "key": key,
                    "year_type": year_type,
                    "answerable": True,
                    "question": q,
                    "gold": f"{d.values[key][q_year]:,}",
                    "other_year_val": f"{d.values[key][other_year]:,}",
                }
            )
        return qs

    results = {}
    for n_docs in (1, 2, 4, 8):
        queries = build_queries_for_n(n_docs)
        sub_doc_ids = []
        for idx in range(n_docs):
            sub_doc_ids.extend(doc_ids_list[idx])

        # 1. Traditional Full-Context (all N docs concatenated into prompt)
        full_prefix_ids = prefix_ids + sub_doc_ids
        torch.cuda.reset_peak_memory_stats()
        full_cache, full_prefill_ms = prefill_cache_fast(model, full_prefix_ids, dev)
        full_kv_mb = kv_cache_mb(full_cache)
        full_ok = 0
        full_dec_ms = []
        for q in queries:
            suf_ids = tok("问题：" + q["question"] + "\n答案：", add_special_tokens=False).input_ids
            text, dt = gen_from_cache_fast(model, tok, full_cache, len(full_prefix_ids), suf_ids, max_new=12, dev=dev)
            full_dec_ms.append(dt)
            cat, _ = exp8.classify_longdoc(text, q, q["doc"])
            full_ok += int(cat == "gold")
        full_peak_gb = torch.cuda.max_memory_allocated() / 1e9
        del full_cache
        torch.cuda.empty_cache()

        # 2. Sparse H2O 20% (only run up to N=4 to keep chunked score time fast, or N=1,2,4,8 cleanly!)
        # 用 256 chunk 测全部 N=1,2,4,8（N=8 约 17k tok，256×17k×12×4B ≈ 209 MB，安全！）
        h2o_cache_full, h2o_scores, _ = exp8.prefill_and_score_h2o(backend, prefix_ids, sub_doc_ids, dev=dev, chunk_size=256)
        h2o_ev = exp8.build_h2o_evicted_cache(h2o_cache_full, h2o_scores, len(prefix_ids), len(sub_doc_ids), keep_ratio=0.20)
        h2o_kv_mb = kv_cache_mb(h2o_ev)
        h2o_active_tok = h2o_ev.get_seq_length()
        del h2o_cache_full, h2o_scores
        torch.cuda.empty_cache()
        h2o_ok = 0
        h2o_dec_ms = []
        for q in queries:
            suf_ids = tok("问题：" + q["question"] + "\n答案：", add_special_tokens=False).input_ids
            text, dt = gen_from_cache_fast(model, tok, h2o_ev, len(full_prefix_ids), suf_ids, max_new=12, dev=dev)
            h2o_dec_ms.append(dt)
            cat, _ = exp8.classify_longdoc(text, q, q["doc"])
            h2o_ok += int(cat == "gold")
        del h2o_ev
        torch.cuda.empty_cache()

        # 3. DocFA-LSE (按公司名选择器只唤醒命中的 1 篇，其余 N-1 篇 g=0 保持冻结在 CPU / 0 活跃上下文)
        torch.cuda.reset_peak_memory_stats()
        lse_ok = 0
        lse_dec_ms, lse_shift_ms, lse_active_toks, lse_kv_mbs = [], [], [], []
        for q in queries:
            # 模拟真实选择器：按公司名命中唯一文档槽（其余 N-1 槽 g=0 不发射）
            hit_idx = next(i for i in range(n_docs) if lib_docs[i].company in q["question"])
            kv_hit = [(k.to(dev), v.to(dev)) for k, v in kv_cpu_lib[hit_idx]]
            cache_lse, total_len, sh_ms = exp11.plug_blocks_lse_cache([kv_prefix, kv_hit], cos, sin)
            lse_shift_ms.append(sh_ms)
            lse_active_toks.append(total_len)
            lse_kv_mbs.append(kv_cache_mb(cache_lse))

            suf_ids = tok("问题：" + q["question"] + "\n答案：", add_special_tokens=False).input_ids
            text, dt = gen_from_cache_fast(model, tok, cache_lse, total_len, suf_ids, max_new=12, dev=dev)
            lse_dec_ms.append(dt)
            cat, _ = exp8.classify_longdoc(text, q, q["doc"])
            lse_ok += int(cat == "gold")
            del cache_lse, kv_hit
        lse_peak_gb = torch.cuda.max_memory_allocated() / 1e9
        torch.cuda.empty_cache()

        avg_lse_tok = sum(lse_active_toks) / len(lse_active_toks)
        avg_lse_kv = sum(lse_kv_mbs) / len(lse_kv_mbs)
        tok_saving_pct = (1.0 - avg_lse_tok / len(full_prefix_ids)) * 100.0
        kv_saving_pct = (1.0 - avg_lse_kv / full_kv_mb) * 100.0
        full_1q_ms = full_prefill_ms + sum(full_dec_ms) / len(full_dec_ms)
        lse_1q_ms = sum(lse_shift_ms) / len(lse_shift_ms) + sum(lse_dec_ms) / len(lse_dec_ms)

        row = {
            "n_docs": n_docs,
            "full_context": {
                "active_tokens": len(full_prefix_ids),
                "kv_mb": round(full_kv_mb, 1),
                "peak_vram_gb": round(full_peak_gb, 2),
                "prefill_ms": round(full_prefill_ms, 1),
                "decode_ms": round(sum(full_dec_ms) / len(full_dec_ms), 1),
                "single_query_e2e_ms": round(full_1q_ms, 1),
                "em": round(full_ok / len(queries), 4),
            },
            "sparse_h2o_20": {
                "active_tokens": int(h2o_active_tok),
                "kv_mb": round(h2o_kv_mb, 1),
                "decode_ms": round(sum(h2o_dec_ms) / len(h2o_dec_ms), 1),
                "em": round(h2o_ok / len(queries), 4),
            },
            "docfa_lse": {
                "active_tokens": round(avg_lse_tok, 1),
                "kv_mb": round(avg_lse_kv, 1),
                "peak_vram_gb": round(lse_peak_gb, 2),
                "shift_ms": round(sum(lse_shift_ms) / len(lse_shift_ms), 2),
                "decode_ms": round(sum(lse_dec_ms) / len(lse_dec_ms), 1),
                "single_query_e2e_ms": round(lse_1q_ms, 1),
                "em": round(lse_ok / len(queries), 4),
            },
            "savings_vs_full": {
                "context_token_saving_pct": round(tok_saving_pct, 1),
                "kv_vram_saving_pct": round(kv_saving_pct, 1),
                "e2e_speedup_x": round(full_1q_ms / max(1e-6, lse_1q_ms), 2),
                "decode_speedup_x": round((sum(full_dec_ms) / len(full_dec_ms)) / max(1e-6, sum(lse_dec_ms) / len(lse_dec_ms)), 2),
            },
        }
        results[str(n_docs)] = row
        print(
            f"  N={n_docs} | Full: tok={row['full_context']['active_tokens']:5d} kv={row['full_context']['kv_mb']:5.1f}MB "
            f"EM={row['full_context']['em']:.3f} e2e={row['full_context']['single_query_e2e_ms']:6.1f}ms (dec={row['full_context']['decode_ms']:.1f}) | "
            f"H2O20: EM={row['sparse_h2o_20']['em']:.3f} | "
            f"DocFA-LSE: tok={row['docfa_lse']['active_tokens']:6.0f} kv={row['docfa_lse']['kv_mb']:4.1f}MB "
            f"EM={row['docfa_lse']['em']:.3f} e2e={row['docfa_lse']['single_query_e2e_ms']:5.1f}ms | "
            f"SAVE={tok_saving_pct:4.1f}% tok, {row['savings_vs_full']['e2e_speedup_x']:.2f}x e2e"
        )
    return {"doc_tok_lens": doc_tok_lens, "doc_encode_ms_mean": round(sum(enc_ms_list) / len(enc_ms_list), 1), "by_n_docs": results}


def run_benchmark_b(model, tok, backend: HFBackend, dev: str = "cuda") -> dict:
    """实验 B：20 轮多轮对话冻结与召回（6 组独立会话，每组含 1 篇 ~4.9k tok 长文档）。

    Turn 1：问长文档精确数字（需文档）
    Turn 2..14（13 轮）：无关对话（不需文档）
    Turn 15：再次问同一篇长文档的另一精确数字（需重新召回）
    Turn 16..20（5 轮）：无关对话（不需文档）
    """
    cos, sin = backend._cos, backend._sin
    docs, tasks = make_eval_suite(seed=42)
    long_docs = [d for d in docs if d.doc_id.startswith("long_")]
    tasks_by_doc = defaultdict(list)
    for t in tasks:
        if t["answerable"]:
            tasks_by_doc[t["doc_id"]].append(t)

    prefix_ids = tok(SHOTS_3 + "文档：\n", add_special_tokens=False).input_ids
    kv_prefix, _ = exp11.encode_block_standalone(model, prefix_ids, dev)

    print(f"\n=== BENCHMARK B: 20-Turn Dialogue Freeze & Recall ({len(long_docs)} sessions × ~4.9k doc) ===")
    full_t1_ok = full_t15_ok = 0
    lse_t1_ok = lse_t15_ok = 0
    full_cum_toks, lse_cum_toks = [], []
    full_avg_kv_mbs, lse_avg_kv_mbs = [], []
    full_total_ms_list, lse_total_ms_list = [], []
    full_filler_ms, lse_filler_ms = [], []

    for d in long_docs:
        d_tasks = tasks_by_doc[d.doc_id]
        # 挑 2 题：第 1 轮取 head/curr，第 15 轮取 mid/prev（测试真实中段长距离召回！）
        t1 = next((x for x in d_tasks if x["pos_bucket"] == "head"), d_tasks[0])
        t15 = next((x for x in d_tasks if x["pos_bucket"] == "mid"), d_tasks[1])

        d_ids = tok(d.text + "\n\n", add_special_tokens=False).input_ids
        kv_doc_gpu, enc_ms = exp11.encode_block_standalone(model, d_ids, dev)
        kv_doc_cpu = [(k.cpu(), v.cpu()) for k, v in kv_doc_gpu]
        del kv_doc_gpu
        torch.cuda.empty_cache()

        # ---------- Arm 1: Traditional Full-Context (文档全程滞留 20 轮 KV 缓存) ----------
        full_ids = prefix_ids + d_ids
        full_cache, ms_pre = prefill_cache_fast(model, full_ids, dev)
        cur_full_len = len(full_ids)
        sess_full_tok_sum = 0
        sess_full_kv_sum = 0.0
        sess_full_ms = ms_pre

        f_idx = 0
        for turn in range(1, 21):
            if turn in (1, 15):
                tq = t1 if turn == 1 else t15
                suf = tok("问题：" + tq["question"] + "\n答案：", add_special_tokens=False).input_ids
                # 评估当前轮（在现有完整对话+文档缓存上继续）
                sess_full_tok_sum += cur_full_len + len(suf)
                sess_full_kv_sum += kv_cache_mb(full_cache)
                text, dt = gen_from_cache_fast(model, tok, full_cache, cur_full_len, suf, max_new=12, dev=dev)
                sess_full_ms += dt
                cat, _ = exp8.classify_longdoc(text, tq, d)
                if turn == 1:
                    full_t1_ok += int(cat == "gold")
                else:
                    full_t15_ok += int(cat == "gold")
                # 把本轮问答追加进持久 KV 缓存
                turn_append = suf + tok(tq["gold"] + "\n\n", add_special_tokens=False).input_ids
            else:
                fq, fa = FILLER_TURNS[f_idx]
                f_idx += 1
                suf = tok("问题：" + fq + "\n答案：", add_special_tokens=False).input_ids
                sess_full_tok_sum += cur_full_len + len(suf)
                sess_full_kv_sum += kv_cache_mb(full_cache)
                # 模拟该轮解码 12 token（文档仍在 KV 中，每步解码必须扫描全部 4.9k 文档 KV！）
                _, dt = gen_from_cache_fast(model, tok, full_cache, cur_full_len, suf, max_new=12, dev=dev)
                sess_full_ms += dt
                full_filler_ms.append(dt)
                turn_append = suf + tok(fa + "\n\n", add_special_tokens=False).input_ids

            # 将本轮写入 persistent full_cache
            pos_app = torch.arange(cur_full_len, cur_full_len + len(turn_append), device=dev).unsqueeze(0)
            with torch.no_grad():
                out_a = model(
                    input_ids=torch.tensor([turn_append], device=dev),
                    past_key_values=full_cache,
                    position_ids=pos_app,
                    use_cache=True,
                    logits_to_keep=1,
                )
            full_cache = out_a.past_key_values
            cur_full_len += len(turn_append)
            del out_a

        full_cum_toks.append(sess_full_tok_sum)
        full_avg_kv_mbs.append(sess_full_kv_sum / 20.0)
        full_total_ms_list.append(sess_full_ms)
        del full_cache
        torch.cuda.empty_cache()

        # ---------- Arm 2: DocFA-LSE (第 1/15 轮插入冻结文档 KV，其余 18 轮 g=0 彻底拔除) ----------
        # 对话主缓存仅包含 SHOTS_3 + 对话历史（不含 4.9k 文档！）
        chat_cache, ms_chat_pre = prefill_cache_fast(model, prefix_ids, dev)
        cur_chat_len = len(prefix_ids)
        sess_lse_tok_sum = 0
        sess_lse_kv_sum = 0.0
        sess_lse_ms = enc_ms + ms_chat_pre  # 包含文档一次性离线编码开销（完全公平！）

        f_idx = 0
        for turn in range(1, 21):
            if turn in (1, 15):
                tq = t1 if turn == 1 else t15
                suf = tok("问题：" + tq["question"] + "\n答案：", add_special_tokens=False).input_ids
                # 唤醒文档槽：把独立文档 KV 搬上 GPU 并通过 RoPE 偏移 LSE 接入前缀+对话缓存之后
                kv_doc_g = [(k.to(dev), v.to(dev)) for k, v in kv_doc_cpu]
                kv_chat_list = [(k.clone(), v.clone()) for k, v in _iter_kv(chat_cache)]
                plugged_cache, plug_len, sh_ms = exp11.plug_blocks_lse_cache([kv_chat_list, kv_doc_g], cos, sin)
                sess_lse_tok_sum += plug_len + len(suf)
                sess_lse_kv_sum += kv_cache_mb(plugged_cache)
                text, dt = gen_from_cache_fast(model, tok, plugged_cache, plug_len, suf, max_new=12, dev=dev)
                sess_lse_ms += sh_ms + dt
                cat, _ = exp8.classify_longdoc(text, tq, d)
                if turn == 1:
                    lse_t1_ok += int(cat == "gold")
                else:
                    lse_t15_ok += int(cat == "gold")
                del plugged_cache, kv_doc_g, kv_chat_list
                turn_append = suf + tok(tq["gold"] + "\n\n", add_special_tokens=False).input_ids
            else:
                # 冻结轮（g=0）：文档完全不在 GPU KV 中！仅在轻量对话缓存上运行
                fq, fa = FILLER_TURNS[f_idx]
                f_idx += 1
                suf = tok("问题：" + fq + "\n答案：", add_special_tokens=False).input_ids
                sess_lse_tok_sum += cur_chat_len + len(suf)
                sess_lse_kv_sum += kv_cache_mb(chat_cache)
                _, dt = gen_from_cache_fast(model, tok, chat_cache, cur_chat_len, suf, max_new=12, dev=dev)
                sess_lse_ms += dt
                lse_filler_ms.append(dt)
                turn_append = suf + tok(fa + "\n\n", add_special_tokens=False).input_ids

            pos_app = torch.arange(cur_chat_len, cur_chat_len + len(turn_append), device=dev).unsqueeze(0)
            with torch.no_grad():
                out_a = model(
                    input_ids=torch.tensor([turn_append], device=dev),
                    past_key_values=chat_cache,
                    position_ids=pos_app,
                    use_cache=True,
                    logits_to_keep=1,
                )
            chat_cache = out_a.past_key_values
            cur_chat_len += len(turn_append)
            del out_a

        lse_cum_toks.append(sess_lse_tok_sum)
        lse_avg_kv_mbs.append(sess_lse_kv_sum / 20.0)
        lse_total_ms_list.append(sess_lse_ms)
        del chat_cache, kv_doc_cpu
        torch.cuda.empty_cache()

    n_s = len(long_docs)
    f_cum = sum(full_cum_toks) / n_s
    l_cum = sum(lse_cum_toks) / n_s
    f_kv = sum(full_avg_kv_mbs) / n_s
    l_kv = sum(lse_avg_kv_mbs) / n_s
    f_ms = sum(full_total_ms_list) / n_s
    l_ms = sum(lse_total_ms_list) / n_s

    res = {
        "n_sessions": n_s,
        "turns_per_session": 20,
        "doc_active_turns": [1, 15],
        "full_context": {
            "turn1_em": round(full_t1_ok / n_s, 4),
            "turn15_em": round(full_t15_ok / n_s, 4),
            "cum_active_tokens_20t": round(f_cum, 0),
            "avg_active_tokens_per_turn": round(f_cum / 20.0, 1),
            "avg_active_kv_mb": round(f_kv, 1),
            "non_doc_turn_lat_ms": round(sum(full_filler_ms) / len(full_filler_ms), 1),
            "total_20t_time_s": round(f_ms / 1000.0, 2),
        },
        "docfa_lse": {
            "turn1_em": round(lse_t1_ok / n_s, 4),
            "turn15_em": round(lse_t15_ok / n_s, 4),
            "cum_active_tokens_20t": round(l_cum, 0),
            "avg_active_tokens_per_turn": round(l_cum / 20.0, 1),
            "avg_active_kv_mb": round(l_kv, 1),
            "non_doc_turn_lat_ms": round(sum(lse_filler_ms) / len(lse_filler_ms), 1),
            "total_20t_time_s": round(l_ms / 1000.0, 2),
        },
        "savings_vs_full": {
            "cum_context_token_saving_pct": round((1.0 - l_cum / f_cum) * 100.0, 1),
            "avg_kv_vram_saving_pct": round((1.0 - l_kv / f_kv) * 100.0, 1),
            "non_doc_turn_speedup_x": round((sum(full_filler_ms) / len(full_filler_ms)) / max(1e-6, sum(lse_filler_ms) / len(lse_filler_ms)), 2),
            "total_20t_speedup_x": round(f_ms / max(1e-6, l_ms), 2),
        },
    }
    print(
        f"  Full-Ctx : T1={res['full_context']['turn1_em']:.3f} T15={res['full_context']['turn15_em']:.3f} | "
        f"cum_tok={res['full_context']['cum_active_tokens_20t']:.0f} avg_kv={res['full_context']['avg_active_kv_mb']:.1f}MB "
        f"filler_lat={res['full_context']['non_doc_turn_lat_ms']}ms total={res['full_context']['total_20t_time_s']}s"
    )
    print(
        f"  DocFA-LSE: T1={res['docfa_lse']['turn1_em']:.3f} T15={res['docfa_lse']['turn15_em']:.3f} | "
        f"cum_tok={res['docfa_lse']['cum_active_tokens_20t']:.0f} avg_kv={res['docfa_lse']['avg_active_kv_mb']:.1f}MB "
        f"filler_lat={res['docfa_lse']['non_doc_turn_lat_ms']}ms total={res['docfa_lse']['total_20t_time_s']}s"
    )
    print(f"  SAVINGS  : {res['savings_vs_full']}")
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL_DEFAULT)
    ap.add_argument("--lora-ckpt", default="fullctx_lora_step400.pt")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="exp13_context_savings.json")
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

    info_lora = exp10.merge_lora_from_ckpt(model, OUT / args.lora_ckpt, dev=dev)
    print(f"merged {args.lora_ckpt} ({info_lora['n_params']:,} params, step={info_lora['step']}) — identical weights for ALL arms")

    backend = HFBackend(model, tok, device=dev, dtype=torch.bfloat16)
    backend._cos, backend._sin = backend._cos.to(dev), backend._sin.to(dev)

    res_a = run_benchmark_a(model, tok, backend, dev)
    res_b = run_benchmark_b(model, tok, backend, dev)

    payload = {
        "model": args.model,
        "lora_ckpt": args.lora_ckpt,
        "benchmark_a_multidoc_library": res_a,
        "benchmark_b_20turn_session": res_b,
    }
    out_path = OUT / args.out
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nsaved -> {out_path}")


if __name__ == "__main__":
    main()
