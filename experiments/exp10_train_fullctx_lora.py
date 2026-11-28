"""N4-Fair：训练同等规模 ~3.27M 参数的 Full-Context LoRA（公平终极裁判）。

与 exp9_train_docfa_v2.py 的严格对齐：
- 参数量：28 层 q_proj/k_proj/v_proj/o_proj LoRA (r=12, scale=1.0) = 3,268,608（对比 DocFA-v2 3,276,112，差 0.23%）；
- 训练/验证数据：完全相同的 make_train_corpus(seed=101)、相同的 54 训练 / 6 验证文档划分、相同的 36 验证题；
- 抽样与优化：完全相同的 rng(0) 2000 样本步抽样序列、grad_accum=4、AdamW lr=5e-4、warmup 10% + cosine 衰减、grad_clip=1.0；
- 显存控制：gradient_checkpointing + 仅切出答案 token 位置过 lm_head（数学梯度完全等价，适配 8GB 显存训练 ~5.5k token 长文档）。
"""

from __future__ import annotations

import argparse
import json
import os
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from longdoc_data import LongDoc, make_prompt_plain, make_train_corpus

OUT = HERE / "results"
MODEL_DEFAULT = os.environ.get("DOCFA_MODEL", "Qwen/Qwen2.5-Coder-1.5B")
TARGET_PROJS = ("q_proj", "k_proj", "v_proj", "o_proj")


class LoRALinear(nn.Module):
    """与 DocFA-v2 完全一致初始化与精度的轻量 LoRA 线性封装。"""

    def __init__(self, base: nn.Linear, rank: int = 12, scale: float = 1.0):
        super().__init__()
        self.base = base
        self.rank = rank
        self.scale = scale
        in_f, out_f = base.in_features, base.out_features
        self.lora_A = nn.Linear(in_f, rank, bias=False)
        self.lora_B = nn.Linear(rank, out_f, bias=False)
        nn.init.normal_(self.lora_A.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = self.lora_B(self.lora_A(x.float())) * self.scale
        return out + delta.to(out.dtype)


def inject_attn_lora(model, rank: int = 12, scale: float = 1.0, dev: str = "cuda") -> Dict[str, LoRALinear]:
    """给 Qwen2 每层的 q/k/v/o 投影挂上 LoRALinear，基座权重保持冻结。"""
    adapters: Dict[str, LoRALinear] = {}
    for layer_idx, layer in enumerate(model.model.layers):
        attn = layer.self_attn
        for name in TARGET_PROJS:
            base = getattr(attn, name)
            wrapped = LoRALinear(base, rank=rank, scale=scale).to(dev)
            # 确保仅 lora_A / lora_B 可训练，基座权重保持 bf16 且冻结
            wrapped.base.requires_grad_(False)
            wrapped.lora_A.float().requires_grad_(True)
            wrapped.lora_B.float().requires_grad_(True)
            setattr(attn, name, wrapped)
            adapters[f"layers.{layer_idx}.{name}"] = wrapped
    return adapters


def lora_state_dict(adapters: Dict[str, LoRALinear]) -> dict:
    return {
        k: {"A": m.lora_A.weight.detach().cpu().clone(), "B": m.lora_B.weight.detach().cpu().clone()}
        for k, m in adapters.items()
    }


def merge_lora_from_ckpt(model, ckpt_path: Path, dev: str = "cuda") -> dict:
    """将保存的 LoRA 权重直接无损合并进基座线性层（推理零额外 hook 开销）。"""
    payload = torch.load(ckpt_path, map_location=dev, weights_only=False)
    scale = float(payload["scale"])
    sd = payload["adapters"]
    with torch.no_grad():
        for key, mats in sd.items():
            _, l_str, proj = key.split(".")
            layer_idx = int(l_str)
            lin: nn.Linear = getattr(model.model.layers[layer_idx].self_attn, proj)
            A = mats["A"].to(dev, dtype=torch.float32)  # [r, in]
            B = mats["B"].to(dev, dtype=torch.float32)  # [out, r]
            delta = (B @ A) * scale
            lin.weight.add_(delta.to(lin.weight.dtype))
    return payload


def forward_answer_loss(model, seq_ids: list[int], answer_start: int, g_ids: list[int], dev: str = "cuda") -> torch.Tensor:
    """仅把答案预测位置送过 lm_head，避免 5.5k×152k 全序列 logits 爆显存，梯度 100% 等价。"""
    inp = torch.tensor([seq_ids], device=dev)
    # 关键：gradient_checkpointing 在输入无 grad 时需要 enable_input_require_grads()
    base_out = model.model(input_ids=inp, use_cache=False)
    h = base_out.last_hidden_state  # [1, L, d]
    h_ans = h[0, answer_start - 1 : answer_start - 1 + len(g_ids)]  # [n_g, d]
    logits = model.lm_head(h_ans).float()  # [n_g, vocab]
    return F.cross_entropy(logits, torch.tensor(g_ids, device=dev))


@torch.no_grad()
def eval_val_nll_and_em(model, tok, val_samples, doc_map: Dict[str, LongDoc], dev: str = "cuda") -> dict:
    model.eval()
    model.gradient_checkpointing_disable()
    model.config.use_cache = True

    nlls = []
    ans_ok = ans_tot = unans_ok = unans_tot = 0

    # 按文档缓存预填 prefix+doc，加速 36 题验证
    by_doc = {}
    for s in val_samples:
        by_doc.setdefault(s["doc_id"], []).append(s)

    for doc_id, d_samples in by_doc.items():
        doc = doc_map[doc_id]
        for s in d_samples:
            prompt = make_prompt_plain(doc.text, s["question"], use_shots=True)
            p_ids = tok(prompt, add_special_tokens=False).input_ids
            g_ids = tok(s["gold"] + "\n", add_special_tokens=False).input_ids
            seq = p_ids + g_ids

            # 1. NLL（仅算答案位）
            base_out = model.model(input_ids=torch.tensor([seq], device=dev), use_cache=False)
            h_ans = base_out.last_hidden_state[0, len(p_ids) - 1 : len(p_ids) - 1 + len(g_ids)]
            logits = model.lm_head(h_ans).float()
            nll = float(F.cross_entropy(logits, torch.tensor(g_ids, device=dev)))
            nlls.append(nll)

            # 2. 贪心生成（最多 10 token；用 logits_to_keep=1 避免 5.5k×152k logits 溢出到共享内存）
            out = model(input_ids=torch.tensor([p_ids], device=dev), use_cache=True, logits_to_keep=1)
            past = out.past_key_values
            nxt = int(out.logits[0, -1].argmax())
            produced = [nxt]
            for _ in range(9):
                if nxt == tok.eos_token_id or (len(produced) >= 2 and "\n" in tok.decode([nxt], skip_special_tokens=True)):
                    break
                out = model(input_ids=torch.tensor([[nxt]], device=dev), past_key_values=past, use_cache=True, logits_to_keep=1)
                past = out.past_key_values
                nxt = int(out.logits[0, -1].argmax())
                produced.append(nxt)
            del past, out, base_out, h_ans, logits
            torch.cuda.empty_cache()
            pred = tok.decode(produced, skip_special_tokens=True).strip().splitlines()[0] if produced else ""
            if s["answerable"]:
                ans_tot += 1
                if s["gold"].replace(",", "") in pred.replace(",", ""):
                    ans_ok += 1
            else:
                unans_tot += 1
                if "未提及" in pred:
                    unans_ok += 1

    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.train()
    torch.cuda.empty_cache()

    return {
        "val_nll": round(sum(nlls) / max(1, len(nlls)), 4),
        "val_ans_em": round(ans_ok / max(1, ans_tot), 4),
        "val_unans_ref": round(unans_ok / max(1, unans_tot), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL_DEFAULT)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--rank", type=int, default=12)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--eval-every", type=int, default=400)
    ap.add_argument("--ckpt-out", default="fullctx_lora_ckpt.pt")
    ap.add_argument("--log-out", default="exp10_fullctx_lora_train.json")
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

    adapters = inject_attn_lora(model, rank=args.rank, scale=args.scale, dev=dev)
    trainable = [p for m in adapters.values() for p in (m.lora_A.weight, m.lora_B.weight)]
    n_params = sum(p.numel() for p in trainable)
    print(f"Full-Context LoRA rank={args.rank} targets={TARGET_PROJS} trainable_params={n_params:,}")

    # 与 exp9_train_docfa_v2.py 完全一致的数据、划分、验证抽样
    docs, samples = make_train_corpus(seed=101, n_short=20, n_med=24, n_long=16, q_per_doc=24)
    doc_map: Dict[str, LongDoc] = {d.doc_id: d for d in docs}
    val_doc_ids = set()
    for bkt in ("short", "medium", "long"):
        cands = [d.doc_id for d in docs if f"_{bkt}_" in d.doc_id]
        val_doc_ids.update(cands[:2])

    train_samples = [s for s in samples if s["doc_id"] not in val_doc_ids]
    val_samples_all = [s for s in samples if s["doc_id"] in val_doc_ids]
    rng_val = random.Random(7)
    val_samples = []
    for vid in sorted(val_doc_ids):
        sub = [s for s in val_samples_all if s["doc_id"] == vid]
        ans_s = [s for s in sub if s["answerable"]]
        unans_s = [s for s in sub if not s["answerable"]]
        val_samples.extend(rng_val.sample(ans_s, min(4, len(ans_s))))
        val_samples.extend(rng_val.sample(unans_s, min(2, len(unans_s))))

    # 预分词：每篇文档只分一次，拼上 prefix/suffix
    p3_head_ids = tok(make_prompt_plain("", "", use_shots=True).split("文档：\n")[0] + "文档：\n", add_special_tokens=False).input_ids
    p0_head_ids = tok("文档：\n", add_special_tokens=False).input_ids
    doc_ids_map = {d.doc_id: tok(d.text, add_special_tokens=False).input_ids for d in docs}
    for s in train_samples:
        s["suf_ids"] = tok("\n\n问题：" + s["question"] + "\n答案：", add_special_tokens=False).input_ids
        s["g_ids"] = tok(s["gold"] + "\n", add_special_tokens=False).input_ids

    tok_lens = [len(x) for x in doc_ids_map.values()]
    print(f"docs={len(docs)} (tok range {min(tok_lens)}~{max(tok_lens)}), train_samples={len(train_samples)}, val_samples={len(val_samples)}")

    opt_steps_total = max(1, args.steps // args.grad_accum)
    warmup_steps = max(10, opt_steps_total // 10)
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)

    def lr_lambda(opt_step: int) -> float:
        if opt_step < warmup_steps:
            return float(opt_step + 1) / float(warmup_steps)
        prog = (opt_step - warmup_steps) / max(1, opt_steps_total - warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    loss_curve, eval_curve = [], []
    val0 = eval_val_nll_and_em(model, tok, val_samples, doc_map, dev)
    eval_curve.append({"step": 0, **val0})
    print(f"[step 0] val_nll={val0['val_nll']:.3f} val_ans_em={val0['val_ans_em']:.3f} val_unans_ref={val0['val_unans_ref']:.3f}")

    best_score = -1.0
    best_step = 0
    rng = random.Random(0)
    running_loss = 0.0
    running_n = 0
    t_loop = time.time()
    torch.cuda.reset_peak_memory_stats()

    opt.zero_grad(set_to_none=True)

    for step in range(1, args.steps + 1):
        s = rng.choice(train_samples)
        use_shots = rng.random() < 0.85
        head = p3_head_ids if use_shots else p0_head_ids
        p_ids = head + doc_ids_map[s["doc_id"]] + s["suf_ids"]
        g_ids = s["g_ids"]
        seq = p_ids + g_ids

        loss = forward_answer_loss(model, seq, len(p_ids), g_ids, dev)
        (loss / args.grad_accum).backward()
        running_loss += float(loss.detach())
        running_n += 1

        if step % args.grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)

        if step % 80 == 0:
            avg_l = running_loss / max(1, running_n)
            elapsed = time.time() - t_loop
            eta = elapsed / step * (args.steps - step)
            peak_gb = torch.cuda.max_memory_allocated() / 1e9
            loss_curve.append({"step": step, "loss": round(avg_l, 4)})
            print(
                f"[step {step:4d}/{args.steps}] loss={avg_l:.4f} lr={sched.get_last_lr()[0]:.2e} "
                f"peak_vram={peak_gb:.2f}GB elapsed={elapsed:.0f}s eta={eta:.0f}s"
            )
            running_loss = 0.0
            running_n = 0

        if step % args.eval_every == 0 or step == args.steps:
            vr = eval_val_nll_and_em(model, tok, val_samples, doc_map, dev)
            eval_curve.append({"step": step, **vr})
            score = 0.7 * vr["val_ans_em"] + 0.3 * vr["val_unans_ref"] - 0.05 * vr["val_nll"]
            marker = ""
            if score > best_score:
                best_score = score
                best_step = step
                OUT.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "rank": args.rank,
                        "scale": args.scale,
                        "targets": list(TARGET_PROJS),
                        "n_params": n_params,
                        "step": step,
                        "val": vr,
                        "adapters": lora_state_dict(adapters),
                    },
                    OUT / args.ckpt_out,
                )
                marker = " *BEST*"
            print(
                f"  >> [eval step {step}] val_nll={vr['val_nll']:.3f} "
                f"val_ans_em={vr['val_ans_em']:.3f} val_unans_ref={vr['val_unans_ref']:.3f}{marker}"
            )

    peak_gb = round(torch.cuda.max_memory_allocated() / 1e9, 3)
    payload = {
        "model": args.model,
        "rank": args.rank,
        "scale": args.scale,
        "targets": list(TARGET_PROJS),
        "n_params": n_params,
        "steps": args.steps,
        "grad_accum": args.grad_accum,
        "lr": args.lr,
        "best_step": best_step,
        "peak_vram_gb": peak_gb,
        "loss_curve": loss_curve,
        "eval_curve": eval_curve,
        "wall_time_s": round(time.time() - t_start, 1),
    }
    log_path = OUT / args.log_out
    log_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\ndone in {payload['wall_time_s']}s | peak_vram={peak_gb}GB | best_step={best_step} | saved -> {OUT / args.ckpt_out} & {log_path}")


if __name__ == "__main__":
    main()
