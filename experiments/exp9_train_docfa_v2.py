"""N4 强训练方案：训练 DocFA-v2 跨层读出适配器（~3.28M 参数，0.21% 基座规模）。

核心特点：
1. 基座权重与文档编码 100% 冻结（严格保持 I1/I2/I3）；
2. 训练数据覆盖多长度（8~115 行）、双年份（curr + prev）、双结构（table + prose）、无答案题（未提及），
   且训练实体（公司 + 业务单元）与 N4 测试集 100% 互斥；
3. 全部训练文档用冻结基座预编码一次后暂存 CPU 内存，训练时仅将当前文档的 bf16 KV 搬至 GPU，
   8GB 显存稳定训练 100+ 行长文档；
4. 损失覆盖答案 token + 换行终止符，避免输出尾随表格分隔符噪声。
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

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from docfa.backends.hf import HFBackend
import docfa_v2 as v2
from longdoc_data import SHOTS_3, make_prompt_plain, make_train_corpus

OUT = HERE / "results"
MODEL_DEFAULT = os.environ.get("DOCFA_MODEL", "Qwen/Qwen2.5-Coder-1.5B")


@torch.no_grad()
def eval_val_nll_and_em(backend, tok, adapter_bank, val_samples, kv_cpu_map, tok_len_map, dev="cuda"):
    """在留出验证文档上测 NLL 与贪心自由生成 EM（覆盖可答 + 无答案）。"""
    adapter_bank.eval()
    nlls = []
    ans_ok = ans_tot = unans_ok = unans_tot = 0

    for s in val_samples:
        kv_gpu = v2.move_kv(kv_cpu_map[s["doc_id"]], dev)
        n_doc = tok_len_map[s["doc_id"]]
        prompt = make_prompt_plain(None, s["question"], use_shots=True)
        p_ids = tok(prompt, add_special_tokens=False).input_ids
        g_ids = tok(s["gold"] + "\n", add_special_tokens=False).input_ids
        seq = p_ids + g_ids

        # 1. NLL
        handles = v2.make_v2_hooks(backend, kv_gpu, n_doc, backend._cos, backend._sin, adapter_bank)
        try:
            logits = backend.model(input_ids=torch.tensor([seq], device=dev)).logits
        finally:
            for h in handles:
                h.remove()
        start = len(p_ids)
        lp = logits[0, start - 1 : start - 1 + len(g_ids)].float()
        nll = float(F.cross_entropy(lp, torch.tensor(g_ids, device=dev)))
        nlls.append(nll)

        # 2. 贪心生成（最多 10 token）
        g_seq = list(p_ids)
        state = {"pos": 0}
        handles = v2.make_v2_hooks(backend, kv_gpu, n_doc, backend._cos, backend._sin, adapter_bank, pos_state=state)
        past = None
        produced = []
        try:
            for _ in range(10):
                cur = g_seq if past is None else [g_seq[-1]]
                state["pos"] = 0 if past is None else len(g_seq) - 1
                out = backend.model(input_ids=torch.tensor([cur], device=dev), past_key_values=past, use_cache=True)
                past = out.past_key_values
                nxt = int(out.logits[0, -1].argmax())
                produced.append(nxt)
                g_seq.append(nxt)
                if nxt == tok.eos_token_id or (len(produced) >= 2 and "\n" in tok.decode([nxt], skip_special_tokens=True)):
                    break
        finally:
            for h in handles:
                h.remove()
        pred = tok.decode(produced, skip_special_tokens=True).strip().splitlines()[0] if produced else ""
        if s["answerable"]:
            ans_tot += 1
            if s["gold"].replace(",", "") in pred.replace(",", ""):
                ans_ok += 1
        else:
            unans_tot += 1
            if "未提及" in pred:
                unans_ok += 1
        del kv_gpu

    adapter_bank.train()
    return {
        "val_nll": round(sum(nlls) / max(1, len(nlls)), 4),
        "val_ans_em": round(ans_ok / max(1, ans_tot), 4),
        "val_unans_ref": round(unans_ok / max(1, unans_tot), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL_DEFAULT)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--steps", type=int, default=1600, help="前向/反向样本步数")
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr-lora", type=float, default=1e-3)
    ap.add_argument("--lr-gate", type=float, default=5e-3)
    ap.add_argument("--eval-every", type=int, default=400)
    ap.add_argument("--ckpt-out", default="docfa_v2_ckpt.pt")
    ap.add_argument("--log-out", default="exp9_docfa_v2_train.json")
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

    H = backend.d_model // backend.head_dim
    adapter_bank = v2.DocFAv2Bank(
        n_layers=backend.num_layers,
        d_model=backend.d_model,
        n_heads=H,
        n_kv_heads=backend.n_kv_heads,
        head_dim=backend.head_dim,
        rank=args.rank,
        init_gate=1.0,
    ).to(dev)
    print(f"DocFA-v2 rank={args.rank} trainable_params={adapter_bank.num_parameters():,}")

    # 构建训练语料（60 篇），从中留出 6 篇（短/中/长各 2 篇）作为训练内验证集，绝不触碰测试实体
    docs, samples = make_train_corpus(seed=101, n_short=20, n_med=24, n_long=16, q_per_doc=24)
    val_doc_ids = set()
    for bkt in ("short", "medium", "long"):
        cands = [d.doc_id for d in docs if f"_{bkt}_" in d.doc_id]
        val_doc_ids.update(cands[:2])

    train_samples = [s for s in samples if s["doc_id"] not in val_doc_ids]
    val_samples_all = [s for s in samples if s["doc_id"] in val_doc_ids]
    # 每篇验证文档抽 6 题（4 可答 + 2 无答案）= 36 题快速验证
    rng_val = random.Random(7)
    val_samples = []
    for vid in sorted(val_doc_ids):
        sub = [s for s in val_samples_all if s["doc_id"] == vid]
        ans_s = [s for s in sub if s["answerable"]]
        unans_s = [s for s in sub if not s["answerable"]]
        val_samples.extend(rng_val.sample(ans_s, min(4, len(ans_s))))
        val_samples.extend(rng_val.sample(unans_s, min(2, len(unans_s))))

    print(f"encoding {len(docs)} docs to CPU bf16 KV cache...")
    t_enc = time.time()
    kv_cpu_map = {}
    tok_len_map = {}
    for d in docs:
        kv_cpu, n_tok = v2.encode_doc_kv_bf16(backend, d.text, dev=dev, store_device="cpu")
        kv_cpu_map[d.doc_id] = kv_cpu
        tok_len_map[d.doc_id] = n_tok
    print(
        f"encoded {len(docs)} docs in {time.time() - t_enc:.1f}s "
        f"(tok range {min(tok_len_map.values())}~{max(tok_len_map.values())}), "
        f"train_samples={len(train_samples)}, val_samples={len(val_samples)}"
    )

    # 预分词训练集（两种提示：80% 3-shot，20% 0-shot）
    for s in train_samples:
        p3 = make_prompt_plain(None, s["question"], use_shots=True)
        p0 = make_prompt_plain(None, s["question"], use_shots=False)
        s["p3_ids"] = tok(p3, add_special_tokens=False).input_ids
        s["p0_ids"] = tok(p0, add_special_tokens=False).input_ids
        s["g_ids"] = tok(s["gold"] + "\n", add_special_tokens=False).input_ids

    opt_steps_total = max(1, args.steps // args.grad_accum)
    warmup_steps = max(10, opt_steps_total // 10)
    opt = torch.optim.AdamW(adapter_bank.param_groups(lr_lora=args.lr_lora, lr_gate=args.lr_gate, weight_decay=0.01))

    def lr_lambda(opt_step: int) -> float:
        if opt_step < warmup_steps:
            return float(opt_step + 1) / float(warmup_steps)
        prog = (opt_step - warmup_steps) / max(1, opt_steps_total - warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    loss_curve, eval_curve = [], []
    val0 = eval_val_nll_and_em(backend, tok, adapter_bank, val_samples, kv_cpu_map, tok_len_map, dev)
    eval_curve.append({"step": 0, **val0})
    print(f"[step 0] val_nll={val0['val_nll']:.3f} val_ans_em={val0['val_ans_em']:.3f} val_unans_ref={val0['val_unans_ref']:.3f}")

    best_score = -1.0
    best_step = 0
    rng = random.Random(0)
    running_loss = 0.0
    running_n = 0
    t_loop = time.time()

    adapter_bank.train()
    opt.zero_grad(set_to_none=True)

    for step in range(1, args.steps + 1):
        s = rng.choice(train_samples)
        use_shots = rng.random() < 0.85
        p_ids = s["p3_ids"] if use_shots else s["p0_ids"]
        g_ids = s["g_ids"]
        seq = p_ids + g_ids

        kv_gpu = v2.move_kv(kv_cpu_map[s["doc_id"]], dev)
        n_doc = tok_len_map[s["doc_id"]]
        handles = v2.make_v2_hooks(backend, kv_gpu, n_doc, backend._cos, backend._sin, adapter_bank)
        try:
            logits = backend.model(input_ids=torch.tensor([seq], device=dev)).logits
            start = len(p_ids)
            lp = logits[0, start - 1 : start - 1 + len(g_ids)].float()
            loss = F.cross_entropy(lp, torch.tensor(g_ids, device=dev))
            (loss / args.grad_accum).backward()
            running_loss += float(loss.detach())
            running_n += 1
        finally:
            for h in handles:
                h.remove()
            del kv_gpu

        if step % args.grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(adapter_bank.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)

        if step % 80 == 0:
            avg_l = running_loss / max(1, running_n)
            elapsed = time.time() - t_loop
            eta = elapsed / step * (args.steps - step)
            loss_curve.append({"step": step, "loss": round(avg_l, 4)})
            print(f"[step {step:4d}/{args.steps}] loss={avg_l:.4f} lr={sched.get_last_lr()[0]:.2e} elapsed={elapsed:.0f}s eta={eta:.0f}s")
            running_loss = 0.0
            running_n = 0

        if step % args.eval_every == 0 or step == args.steps:
            vr = eval_val_nll_and_em(backend, tok, adapter_bank, val_samples, kv_cpu_map, tok_len_map, dev)
            eval_curve.append({"step": step, **vr})
            score = 0.7 * vr["val_ans_em"] + 0.3 * vr["val_unans_ref"] - 0.05 * vr["val_nll"]
            marker = ""
            if score > best_score:
                best_score = score
                best_step = step
                v2.save_v2_ckpt(adapter_bank, OUT / args.ckpt_out, extra={"step": step, **vr})
                marker = " *BEST*"
            print(
                f"  >> [eval step {step}] val_nll={vr['val_nll']:.3f} "
                f"val_ans_em={vr['val_ans_em']:.3f} val_unans_ref={vr['val_unans_ref']:.3f}{marker}"
            )

    # 总结学到的门控与 null key 范数
    g_bases = torch.cat([layer.g_base.detach().cpu() for layer in adapter_bank.layers])
    k_null_norms = [round(float(layer.k_null.detach().float().norm()), 4) for layer in adapter_bank.layers]
    payload = {
        "model": args.model,
        "rank": args.rank,
        "n_params": adapter_bank.num_parameters(),
        "steps": args.steps,
        "grad_accum": args.grad_accum,
        "lr_lora": args.lr_lora,
        "lr_gate": args.lr_gate,
        "best_step": best_step,
        "loss_curve": loss_curve,
        "eval_curve": eval_curve,
        "g_base_stats": {
            "mean": round(float(g_bases.mean()), 4),
            "std": round(float(g_bases.std()), 4),
            "min": round(float(g_bases.min()), 4),
            "max": round(float(g_bases.max()), 4),
        },
        "k_null_l2_per_layer": k_null_norms,
        "wall_time_s": round(time.time() - t_start, 1),
    }
    log_path = OUT / args.log_out
    log_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\ndone in {payload['wall_time_s']}s | best_step={best_step} | saved -> {OUT / args.ckpt_out} & {log_path}")


if __name__ == "__main__":
    main()
