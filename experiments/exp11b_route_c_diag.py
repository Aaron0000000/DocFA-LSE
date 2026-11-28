"""exp11b：快速诊断 Route C 两个关键现象：
1. lse_lora_transfer 在 N4 144 题上为何反超 full_context_lora（96.3% vs 91.7%）——打印全部错例；
2. lse_AB 在 N0 60 题上 63.3% 抄 B（而 lse_A 是 91.7%）的根因：
   - 测 lse_BA（把 A 放后面、B 放前面）检验是否纯粹是「后块/近因/重复 sink 压制前块」；
   - 测 lse_AB + 门控选择器（按公司名把 B 设 g=0 拔除）；
   - 测合并 fullctx_lora_step400.pt 后的 lse_A / lse_AB / lse_BA。
结果写 results/exp11b_route_c_diag.json。
"""

from __future__ import annotations

import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from docfa.backends.hf import HFBackend
import exp7_m2_freegen as exp7
import exp8_longdoc_bench as exp8
import exp10_train_fullctx_lora as exp10
import exp11_route_c_lse as exp11

OUT = HERE / "results"
MODEL_DEFAULT = os.environ.get("DOCFA_MODEL", "Qwen/Qwen2.5-Coder-1.5B")


def eval_n0_variants(model, tok, backend: HFBackend, tag: str, dev: str = "cuda") -> dict:
    cos, sin = backend._cos, backend._sin
    pairs = exp7.build_pairs(20, seed=11, question_style="fixed")
    prefix_ids = tok(exp7.SHOTS_FIXED + "文档：\n", add_special_tokens=False).input_ids
    kv_prefix, _ = exp11.encode_block_standalone(model, prefix_ids, dev)

    kv_a_map, kv_b_map = {}, {}
    for i, p in enumerate(pairs):
        kv_a_map[i], _ = exp11.encode_block_standalone(model, tok(p.text_a + "\n\n", add_special_tokens=False).input_ids, dev)
        kv_b_map[i], _ = exp11.encode_block_standalone(model, tok(p.text_b + "\n\n", add_special_tokens=False).input_ids, dev)

    # 也把 A/B 各自跳过首 1 个 token（去掉第二块重复的 pos-0 sink）作为诊断消融
    def strip_first_tok(kv):
        return [(k[:, :, 1:, :], v[:, :, 1:, :]) for k, v in kv]

    tasks = []
    for p_idx, p in enumerate(pairs):
        for it in p.items:
            tasks.append(
                {
                    "pair_idx": p_idx,
                    "pair": p,
                    "item": it,
                    "question": exp7.format_question(p.company_a, p.year, it, p.unit, question_style="fixed"),
                }
            )

    out = {}
    for arm in ("lse_A", "lse_AB", "lse_BA", "lse_AB_strip_b0", "lse_AB_selector"):
        counts = defaultdict(int)
        for p_idx, p in enumerate(pairs):
            if arm == "lse_A":
                blks = [kv_prefix, kv_a_map[p_idx]]
            elif arm == "lse_AB":
                blks = [kv_prefix, kv_a_map[p_idx], kv_b_map[p_idx]]
            elif arm == "lse_BA":
                blks = [kv_prefix, kv_b_map[p_idx], kv_a_map[p_idx]]
            elif arm == "lse_AB_strip_b0":
                blks = [kv_prefix, kv_a_map[p_idx], strip_first_tok(kv_b_map[p_idx])]
            else:
                blks = None

            if blks is not None:
                cache, total_len, _ = exp11.plug_blocks_lse_cache(blks, cos, sin)
            else:
                cache, total_len = None, 0

            for t in [x for x in tasks if x["pair_idx"] == p_idx]:
                if arm == "lse_AB_selector":
                    # 硬选择器：检查题干包含哪个公司名，只把匹配槽置 g=1，另一槽 g=0 拔除
                    if p.company_a in t["question"] and p.company_b not in t["question"]:
                        sel_blks = [kv_prefix, kv_a_map[p_idx]]
                    elif p.company_b in t["question"] and p.company_a not in t["question"]:
                        sel_blks = [kv_prefix, kv_b_map[p_idx]]
                    else:
                        sel_blks = [kv_prefix, kv_a_map[p_idx], kv_b_map[p_idx]]
                    c_use, l_use, _ = exp11.plug_blocks_lse_cache(sel_blks, cos, sin)
                else:
                    c_use, l_use = cache, total_len

                suf_ids = tok("问题：" + t["question"] + "\n答案：", add_special_tokens=False).input_ids
                text = exp8.gen_with_cached_prefix(model, tok, c_use, l_use, suf_ids, max_new=10, dev=dev)
                num = exp7.parse_number(text)
                coarse, _ = exp7.classify_output(num, p, t["item"])
                counts[coarse] += 1
                if arm == "lse_AB_selector":
                    del c_use
            if cache is not None:
                del cache

        n = len(tasks)
        res = {k: round(counts[k] / n, 4) for k in ("gold", "b_same_year", "prev_year", "other_number", "no_number")}
        out[arm] = res
        print(f"[{tag}] {arm:16s} gold={res['gold']:.3f} b_curr={res['b_same_year']:.3f} prev={res['prev_year']:.3f} other={res['other_number']:.3f}")
    return out


def main() -> None:
    # 1. 打印 exp11 中 lse_lora_transfer 在 N4 144 题的全部错例
    d11 = json.loads((OUT / "exp11_route_c_lse.json").read_text(encoding="utf-8"))
    lt = d11["n4_longdoc"]["lse_lora_transfer"]
    print("=== lse_lora_transfer N4 breakdown ===")
    print("cats:", lt["category_counts"], f"table={lt['table_em']:.4f} prose={lt['prose_em']:.4f}")
    errs = [r for r in lt["records"] if (r["answerable"] and r["category"] != "gold") or (not r["answerable"] and r["category"] != "correct_refusal")]
    print(f"ALL errors ({len(errs)}/144):")
    for e in errs:
        print(f"  {e['length_bucket']:6s} {e['style']:5s} {e['pos_bucket']:12s} {e['year_type']:4s} cat={e['category']:20s} key={e['key']} gold={e['gold']} out={e['out']!r}")

    # 2. 跑 N0 多文档顺序与 sink 诊断（base + lora）
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = "cuda"
    tok = AutoTokenizer.from_pretrained(MODEL_DEFAULT, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    try:
        model = AutoModelForCausalLM.from_pretrained(MODEL_DEFAULT, dtype=torch.bfloat16, attn_implementation="sdpa")
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(MODEL_DEFAULT, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    model = model.to(dev).eval()
    model.requires_grad_(False)
    backend = HFBackend(model, tok, device=dev, dtype=torch.bfloat16)
    backend._cos, backend._sin = backend._cos.to(dev), backend._sin.to(dev)

    print("\n=== N0 Route C Multi-Doc Diagnosis (BASE) ===")
    res_base = eval_n0_variants(model, tok, backend, "BASE", dev)

    exp10.merge_lora_from_ckpt(model, OUT / "fullctx_lora_step400.pt", dev=dev)
    print("\n=== N0 Route C Multi-Doc Diagnosis (LORA) ===")
    res_lora = eval_n0_variants(model, tok, backend, "LORA", dev)

    out_path = OUT / "exp11b_route_c_diag.json"
    out_path.write_text(json.dumps({"base": res_base, "lora": res_lora}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nsaved -> {out_path}")


if __name__ == "__main__":
    main()
