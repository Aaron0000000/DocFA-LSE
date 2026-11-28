"""exp12：Route C 多文档同时插入微调（冻结文档 KV，仅微调 query 侧 LoRA）。

核心设计：
1. 文档用冻结基座单独编码一次（lora_enabled=False），严格保持 I2（文档 KV 永久可复用）；
2. 推理/训练 query 时开启 q/k/v/o LoRA (r=12, 3.27M)，学习在 1/2/3 篇独立编码的 LSE 融合块中
   按公司名、科目、年份精确选择目标来源，彻底消除「后块偏置」；
3. 训练公司池与 N0 测试公司池 100% 互斥；
4. 评测：N0 60 题（lse_A / lse_AB / lse_BA）+ 3 篇独立文档同插（目标在 pos 0 / 1 / 2）。

结果写入 results/exp12_route_c_multidoc.json 与 results/route_c_multidoc_lora.pt。
"""

from __future__ import annotations

import argparse
import json
import os
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from docfa.backends.hf import HFBackend
import exp7_m2_freegen as exp7
import exp8_longdoc_bench as exp8
import exp11_route_c_lse as exp11

OUT = HERE / "results"
MODEL_DEFAULT = os.environ.get("DOCFA_MODEL", "Qwen/Qwen2.5-Coder-1.5B")
TARGET_PROJS = ("q_proj", "k_proj", "v_proj", "o_proj")

# 与 exp7 测试公司池 (远山/北辰/联合/恒远/启明 × 科技/制造/医药/能源) 100% 互斥
TRAIN_PREFIX = ["海川", "天枢", "嘉禾", "磐石", "盛景", "新元", "润泽", "青云"]
TRAIN_SUFFIX = ["实业", "重工", "控股", "工业", "装备", "精密"]


class ToggleLoRALinear(nn.Module):
    """支持开关的轻量 LoRA：文档编码时关闭（保冻结基座 KV），query 解码时开启。"""

    def __init__(self, base: nn.Linear, rank: int = 12, scale: float = 1.0):
        super().__init__()
        self.base = base
        self.rank = rank
        self.scale = scale
        self.enabled = True
        self.lora_A = nn.Linear(base.in_features, rank, bias=False)
        self.lora_B = nn.Linear(rank, base.out_features, bias=False)
        nn.init.normal_(self.lora_A.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.enabled:
            return out
        delta = self.lora_B(self.lora_A(x.float())) * self.scale
        return out + delta.to(out.dtype)


def inject_toggle_lora(model, rank: int = 12, scale: float = 1.0, dev: str = "cuda") -> Dict[str, ToggleLoRALinear]:
    adapters: Dict[str, ToggleLoRALinear] = {}
    for layer_idx, layer in enumerate(model.model.layers):
        attn = layer.self_attn
        for name in TARGET_PROJS:
            base = getattr(attn, name)
            w = ToggleLoRALinear(base, rank=rank, scale=scale).to(dev)
            w.base.requires_grad_(False)
            w.lora_A.float().requires_grad_(True)
            w.lora_B.float().requires_grad_(True)
            setattr(attn, name, w)
            adapters[f"layers.{layer_idx}.{name}"] = w
    return adapters


def set_lora_enabled(adapters: Dict[str, ToggleLoRALinear], flag: bool) -> None:
    for m in adapters.values():
        m.enabled = flag


def build_train_groups(n_groups: int = 60, seed: int = 77):
    """生成 60 组训练三元组文档（A/B/C 同科目同年份不同公司），公司名与测试集 100% 互斥。"""
    rng = random.Random(seed)
    groups = []
    for _ in range(n_groups):
        year = rng.choice([2023, 2024])
        unit = rng.choice(exp7.UNITS)
        items = rng.sample(exp7.ITEMS, 3)
        comps = []
        while len(comps) < 3:
            c = rng.choice(TRAIN_PREFIX) + rng.choice(TRAIN_SUFFIX) + f"{rng.randint(1, 99):02d}"
            if c not in comps:
                comps.append(c)
        docs = []
        for c in comps:
            vals = {it: {year - 1: rng.randrange(10_000, 9_999_999), year: rng.randrange(10_000, 9_999_999)} for it in items}
            text = exp7.render(c, year, unit, items, vals, question_style="fixed")
            docs.append({"company": c, "vals": vals, "text": text})
        groups.append({"year": year, "unit": unit, "items": items, "docs": docs})
    return groups


def build_3doc_eval_triples(pairs: list, seed: int = 99):
    """在 N0 原 20 组测试对 (A, B) 基础上，从另一组借一篇同年份不重名文档 C 组成 3 文档评测组。"""
    rng = random.Random(seed)
    triples = []
    for i, p in enumerate(pairs):
        # 找一个公司名与 A/B 均不同的干扰文档 C（重写成同科目同年份以保持最高干扰强度）
        other = pairs[(i + 7) % len(pairs)]
        cc = other.company_b if other.company_b not in (p.company_a, p.company_b) else other.company_a
        vc = {it: {p.year - 1: rng.randrange(10_000, 9_999_999), p.year: rng.randrange(10_000, 9_999_999)} for it in p.items}
        text_c = exp7.render(cc, p.year, p.unit, p.items, vc, question_style="fixed")
        triples.append((p, cc, vc, text_c))
    return triples


def eval_all(model, tok, backend: HFBackend, adapters: Dict[str, ToggleLoRALinear], dev: str = "cuda") -> dict:
    cos, sin = backend._cos, backend._sin
    pairs = exp7.build_pairs(20, seed=11, question_style="fixed")
    triples = build_3doc_eval_triples(pairs, seed=99)

    # 1. 文档与前缀均用冻结基座编码（lora_enabled=False）
    set_lora_enabled(adapters, False)
    prefix_ids = tok(exp7.SHOTS_FIXED + "文档：\n", add_special_tokens=False).input_ids
    kv_prefix, _ = exp11.encode_block_standalone(model, prefix_ids, dev)

    kv_a, kv_b, kv_c = {}, {}, {}
    for i, (p, _cc, _vc, text_c) in enumerate(triples):
        kv_a[i], _ = exp11.encode_block_standalone(model, tok(p.text_a + "\n\n", add_special_tokens=False).input_ids, dev)
        kv_b[i], _ = exp11.encode_block_standalone(model, tok(p.text_b + "\n\n", add_special_tokens=False).input_ids, dev)
        kv_c[i], _ = exp11.encode_block_standalone(model, tok(text_c + "\n\n", add_special_tokens=False).input_ids, dev)

    # 2. Query 解码阶段开启 LoRA
    set_lora_enabled(adapters, True)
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

    arm_specs = {
        "lse_A": lambda i: [kv_prefix, kv_a[i]],
        "lse_AB": lambda i: [kv_prefix, kv_a[i], kv_b[i]],
        "lse_BA": lambda i: [kv_prefix, kv_b[i], kv_a[i]],
        "lse_ABC_pos0": lambda i: [kv_prefix, kv_a[i], kv_b[i], kv_c[i]],
        "lse_ABC_pos1": lambda i: [kv_prefix, kv_b[i], kv_a[i], kv_c[i]],
        "lse_ABC_pos2": lambda i: [kv_prefix, kv_b[i], kv_c[i], kv_a[i]],
    }

    results = {}
    for arm, blk_fn in arm_specs.items():
        counts = defaultdict(int)
        lats = []
        for p_idx, p in enumerate(pairs):
            cache, total_len, _ = exp11.plug_blocks_lse_cache(blk_fn(p_idx), cos, sin)
            for t in [x for x in tasks if x["pair_idx"] == p_idx]:
                suf_ids = tok("问题：" + t["question"] + "\n答案：", add_special_tokens=False).input_ids
                t0 = time.perf_counter()
                text = exp8.gen_with_cached_prefix(model, tok, cache, total_len, suf_ids, max_new=10, dev=dev)
                lats.append((time.perf_counter() - t0) * 1000.0)
                num = exp7.parse_number(text)
                coarse, _ = exp7.classify_output(num, p, t["item"])
                counts[coarse] += 1
            del cache
        n = len(tasks)
        res = {k: round(counts[k] / n, 4) for k in ("gold", "b_same_year", "prev_year", "other_number", "no_number")}
        res["lat_ms_mean"] = round(sum(lats) / len(lats), 1)
        results[arm] = res
        print(
            f"  {arm:14s} gold={res['gold']:.3f} b_curr={res['b_same_year']:.3f} "
            f"prev={res['prev_year']:.3f} other={res['other_number']:.3f} lat={res['lat_ms_mean']}ms"
        )
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL_DEFAULT)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--rank", type=int, default=12)
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--out", default="exp12_route_c_multidoc.json")
    ap.add_argument("--ckpt-out", default="route_c_multidoc_lora.pt")
    args = ap.parse_args()

    torch.manual_seed(0)
    random.seed(0)
    dev = args.device
    t_start = time.time()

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
    cos, sin = backend._cos, backend._sin

    adapters = inject_toggle_lora(model, rank=args.rank, scale=1.0, dev=dev)
    trainable = [p for m in adapters.values() for p in (m.lora_A.weight, m.lora_B.weight)]
    n_params = sum(p.numel() for p in trainable)
    print(f"Route C Multi-Doc Query LoRA rank={args.rank} trainable_params={n_params:,}")

    # 预编码 60 组 × 3 篇 = 180 篇训练文档（全用冻结基座 lora_enabled=False，存 CPU 省显存）
    set_lora_enabled(adapters, False)
    prefix_ids = tok(exp7.SHOTS_FIXED + "文档：\n", add_special_tokens=False).input_ids
    kv_prefix, _ = exp11.encode_block_standalone(model, prefix_ids, dev)

    groups = build_train_groups(n_groups=60, seed=77)
    t_enc = time.time()
    for g in groups:
        for d in g["docs"]:
            ids = tok(d["text"] + "\n\n", add_special_tokens=False).input_ids
            kv_gpu, _ = exp11.encode_block_standalone(model, ids, dev)
            d["kv_cpu"] = [(k.cpu(), v.cpu()) for k, v in kv_gpu]
    print(f"pre-encoded {len(groups) * 3} train docs (frozen base) in {time.time() - t_enc:.1f}s")

    # 开启 query 侧 LoRA 训练
    set_lora_enabled(adapters, True)
    opt_steps = max(1, args.steps // args.grad_accum)
    warmup = max(10, opt_steps // 10)
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)

    def lr_lambda(s: int) -> float:
        if s < warmup:
            return float(s + 1) / float(warmup)
        prog = (s - warmup) / max(1, opt_steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    rng = random.Random(0)
    torch.cuda.reset_peak_memory_stats()
    opt.zero_grad(set_to_none=True)

    loss_curve = []
    run_loss, run_n = 0.0, 0
    t_loop = time.time()

    for step in range(1, args.steps + 1):
        g = rng.choice(groups)
        # 20% K=1, 50% K=2, 30% K=3，目标随机放在任意位置
        r_k = rng.random()
        k_docs = 1 if r_k < 0.2 else (2 if r_k < 0.7 else 3)
        chosen_docs = rng.sample(g["docs"], k_docs)
        target_doc = rng.choice(chosen_docs)

        item = rng.choice(g["items"])
        q_year = g["year"] if rng.random() < 0.5 else (g["year"] - 1)
        q_str = exp7.format_question(target_doc["company"], q_year, item, g["unit"], question_style="fixed")
        gold_str = f"{target_doc['vals'][item][q_year]:,}"

        suf_ids = tok("问题：" + q_str + "\n答案：", add_special_tokens=False).input_ids
        g_ids = tok(gold_str + "\n", add_special_tokens=False).input_ids
        q_seq = suf_ids + g_ids

        # 搬当前 1~3 篇独立文档 KV 到 GPU 并用 RoPE 偏移拼入 LSE 缓存
        blks = [kv_prefix] + [[(k.to(dev), v.to(dev)) for k, v in d["kv_cpu"]] for d in chosen_docs]
        cache, total_len, _ = exp11.plug_blocks_lse_cache(blks, cos, sin)
        pos = torch.arange(total_len, total_len + len(q_seq), device=dev).unsqueeze(0)

        out = model(input_ids=torch.tensor([q_seq], device=dev), past_key_values=cache, position_ids=pos, use_cache=False)
        start = len(suf_ids)
        lp = out.logits[0, start - 1 : start - 1 + len(g_ids)].float()
        loss = F.cross_entropy(lp, torch.tensor(g_ids, device=dev))
        (loss / args.grad_accum).backward()
        run_loss += float(loss.detach())
        run_n += 1
        del cache, blks, out

        if step % args.grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)

        if step % 100 == 0:
            avg_l = run_loss / max(1, run_n)
            el = time.time() - t_loop
            loss_curve.append({"step": step, "loss": round(avg_l, 4)})
            print(f"[step {step:4d}/{args.steps}] loss={avg_l:.4f} lr={sched.get_last_lr()[0]:.2e} elapsed={el:.0f}s")
            run_loss, run_n = 0.0, 0

    train_s = round(time.time() - t_loop, 1)
    peak_gb = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    print(f"\ntrain done in {train_s}s | peak_vram={peak_gb}GB\n\n=== EVAL ON UNSEEN N0 TEST COMPANIES (60 tasks × 6 arms) ===")

    eval_res = eval_all(model, tok, backend, adapters, dev)

    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "rank": args.rank,
            "scale": 1.0,
            "targets": list(TARGET_PROJS),
            "n_params": n_params,
            "steps": args.steps,
            "adapters": {k: {"A": m.lora_A.weight.detach().cpu(), "B": m.lora_B.weight.detach().cpu()} for k, m in adapters.items()},
        },
        OUT / args.ckpt_out,
    )
    payload = {
        "model": args.model,
        "rank": args.rank,
        "n_params": n_params,
        "steps": args.steps,
        "train_time_s": train_s,
        "peak_vram_gb": peak_gb,
        "loss_curve": loss_curve,
        "eval_unseen": eval_res,
        "wall_time_s": round(time.time() - t_start, 1),
    }
    out_path = OUT / args.out
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nsaved -> {out_path} & {OUT / args.ckpt_out}")


if __name__ == "__main__":
    main()
