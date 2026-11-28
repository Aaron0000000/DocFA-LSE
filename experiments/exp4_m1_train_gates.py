"""M1：从 M0 热启动出发，只训「每层每头的门控」（28×12=336 个标量）。

参数化（由 M0 的发现决定）：
    每层：attn_out + o_proj( read_out ⊙ g_layer )
    g_layer 是 12 个标量，初始化为 1.0，正好等价于 M0。

数据：120 篇多模板文档 → 1200 条训练；留出同模板 60 题、不同结构（要点列表）60 题。
结果写 results/exp4_m1_gates.json。
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from docfa.backends.hf import HFBackend, _iter_kv
from docfa.reader import SlotReader, dense_cross_attention
from docfa.rope import apply_rope
from docfa.slot import DocumentSlot
from docfa.types import SlotMeta

from m1_data import build_corpus

OUT = Path(__file__).parent / "results"
MODEL_DEFAULT = os.environ.get("DOCFA_MODEL", "Qwen/Qwen2.5-Coder-1.5B")


class GateBank(torch.nn.Module):
    def __init__(self, n_layers: int, n_heads: int):
        super().__init__()
        self.g = torch.nn.Parameter(torch.ones(n_layers, n_heads))


def build_slot(backend, doc, doc_id: int, dev):
    ids = backend.tokenize(doc.text)
    with torch.no_grad():
        out = backend.model(input_ids=torch.tensor([ids], device=dev), use_cache=True)
    kv = [(k[0].detach().float(), v[0].detach().float()) for k, v in _iter_kv(out.past_key_values)]
    meta = SlotMeta(slot_id=f"s{doc_id}", doc_id=str(doc_id), content_hash=str(doc_id), n_tokens=len(ids))
    return DocumentSlot(meta, kv=kv, pi=torch.zeros(64), token_ids=ids)


def make_hooks(backend, slot, cos, sin, gate_bank, w32, pos_state=None):
    model = backend.model
    dh = backend.head_dim
    H = backend.d_model // dh
    handles = []

    for layer in range(backend.num_layers):
        attn = model.model.layers[layer].self_attn

        def hook(module, args, kwargs, output, layer=layer, attn=attn):
            h_in = kwargs.get("hidden_states") if kwargs else None
            if h_in is None:
                h_in = args[0]
            b, l, _ = h_in.shape
            q = attn.q_proj(h_in).view(b, l, H, dh).transpose(1, 2).float()

            anchor = slot.meta.n_tokens + (pos_state["pos"] if pos_state is not None else 0)
            pos = torch.arange(anchor, anchor + l, device=h_in.device)
            q = apply_rope(q, cos[pos].unsqueeze(0).unsqueeze(1), sin[pos].unsqueeze(0).unsqueeze(1))

            k, v = slot.kv[layer]
            o, _ = dense_cross_attention(q, k.unsqueeze(0), v.unsqueeze(0))  # [b,H,l,dh]
            o = o * gate_bank.g[layer].view(1, H, 1, 1)
            o = o.transpose(1, 2).reshape(b, l, H * dh).float()

            delta = F.linear(o, w32[layer])
            out = output[0] if isinstance(output, (tuple, list)) else output
            out = out + delta.to(out.dtype)
            return (out,) + tuple(output[1:]) if isinstance(output, (tuple, list)) else out

        handles.append(attn.register_forward_hook(hook, with_kwargs=True))
    return handles


def forward_seq(backend, slot, cos, sin, gate_bank, w32, seq_ids, dev):
    handles = make_hooks(backend, slot, cos, sin, gate_bank, w32)
    try:
        logits = backend.model(input_ids=torch.tensor([seq_ids], device=dev)).logits
    finally:
        for h in handles:
            h.remove()
    return logits


def mean_logprob(logits, ids, start):
    lp = torch.log_softmax(logits[0].float(), dim=-1)
    total, n = 0.0, 0
    for i in range(start, len(ids)):
        total += float(lp[i - 1, ids[i]])
        n += 1
    return total / max(1, n)


@torch.no_grad()
def evaluate(backend, tok, slots, pairs, cos, sin, gate_bank, w32, dev):
    correct, margins = 0, []
    for p in pairs:
        slot = slots[p["doc_id"]]
        suffix_ids = p["suffix_ids"]
        sc = {}
        for key in ("gold", "distractor"):
            cand_ids = p[f"{key}_ids"]
            seq = suffix_ids + cand_ids
            logits = forward_seq(backend, slot, cos, sin, gate_bank, w32, seq, dev)
            sc[key] = mean_logprob(logits, seq, len(suffix_ids))
        correct += int(sc["gold"] > sc["distractor"])
        margins.append(sc["gold"] - sc["distractor"])
    return correct / max(1, len(pairs)), sum(margins) / max(1, len(margins))


def prepare_pairs(pairs, tok):
    out = []
    for p in pairs:
        suffix = "\n\n问题：" + p["question"] + "\n答案："
        out.append(
            {
                "doc_id": p["doc_id"],
                "suffix_ids": tok(suffix, add_special_tokens=False).input_ids,
                "gold_ids": tok(p["gold"], add_special_tokens=False).input_ids,
                "distractor_ids": tok(p["distractor"], add_special_tokens=False).input_ids,
            }
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL_DEFAULT)
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--lr", type=float, default=5e-2)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--question-style", default="glued", choices=["glued", "fixed"])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    torch.manual_seed(0)
    random.seed(0)
    dev = args.device
    t_start = time.time()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    try:
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, attn_implementation="sdpa")
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    model = model.to(dev).eval()
    model.requires_grad_(False)
    backend = HFBackend(model, tok, device=dev, dtype=torch.bfloat16)
    cos, sin = backend.rope_cache()
    cos, sin = cos.to(dev), sin.to(dev)

    w32 = {i: backend.model.model.layers[i].self_attn.o_proj.weight.detach().float() for i in range(backend.num_layers)}
    gate_bank = GateBank(backend.num_layers, backend.d_model // backend.head_dim).to(dev)

    train_docs, train_pairs = build_corpus(80, 12, "table", seed=1, question_style=args.question_style)
    same_docs, same_pairs = build_corpus(12, 5, "table", seed=2, question_style=args.question_style)
    bullet_docs, bullet_pairs = build_corpus(12, 5, "bullet", seed=3, question_style=args.question_style)

    all_docs = train_docs + same_docs + bullet_docs
    slots = {}
    for i, d in enumerate(all_docs):
        slots[i] = build_slot(backend, d, i, dev)

    # doc_id 映射：build_corpus 是「按文档顺序、每篇 per_doc 题」排列
    def assign(pairs, offset, per_doc):
        for k, item in enumerate(pairs):
            item["doc_id"] = offset + k // per_doc

    assign(train_pairs, 0, 12)
    assign(same_pairs, 80, 5)
    assign(bullet_pairs, 92, 5)

    train_pairs = prepare_pairs(train_pairs, tok)
    same_pairs = prepare_pairs(same_pairs, tok)
    bullet_pairs = prepare_pairs(bullet_pairs, tok)

    print(f"docs={len(slots)} train={len(train_pairs)} dev_same={len(same_pairs)} dev_bullet={len(bullet_pairs)}")
    print(f"gates={gate_bank.g.numel()} params, steps={args.steps}, lr={args.lr}")

    opt = torch.optim.Adam([gate_bank.g], lr=args.lr)
    loss_curve, eval_curve = [], []

    acc0, m0 = evaluate(backend, tok, slots, same_pairs, cos, sin, gate_bank, w32, dev)
    accb0, mb0 = evaluate(backend, tok, slots, bullet_pairs, cos, sin, gate_bank, w32, dev)
    eval_curve.append({"step": 0, "same_acc": round(acc0, 4), "bullet_acc": round(accb0, 4)})
    print(f"[step 0] same={acc0:.3f} bullet={accb0:.3f}")

    rng = random.Random(0)
    for step in range(1, args.steps + 1):
        p = rng.choice(train_pairs)
        seq = p["suffix_ids"] + p["gold_ids"]
        logits = forward_seq(backend, slots[p["doc_id"]], cos, sin, gate_bank, w32, seq, dev)
        s = len(p["suffix_ids"])
        lp = logits[0, s - 1 : s - 1 + len(p["gold_ids"])].float()
        loss = F.cross_entropy(lp, torch.tensor(p["gold_ids"], device=dev))

        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)

        if step % 50 == 0:
            loss_curve.append({"step": step, "loss": round(float(loss.detach()), 4)})

        if step % args.eval_every == 0:
            acc, m = evaluate(backend, tok, slots, same_pairs, cos, sin, gate_bank, w32, dev)
            accb, mb = evaluate(backend, tok, slots, bullet_pairs, cos, sin, gate_bank, w32, dev)
            eval_curve.append({"step": step, "same_acc": round(acc, 4), "bullet_acc": round(accb, 4)})
            print(f"[step {step}] loss={float(loss):.3f} same={acc:.3f} bullet={accb:.3f}")

    g = gate_bank.g.detach().float().cpu()
    payload = {
        "model": args.model,
        "question_style": args.question_style,
        "steps": args.steps,
        "lr": args.lr,
        "n_params": int(gate_bank.g.numel()),
        "data": {"train_pairs": len(train_pairs), "dev_same": len(same_pairs), "dev_bullet": len(bullet_pairs)},
        "loss_curve": loss_curve,
        "eval_curve": eval_curve,
        "gates": {
            "mean": round(float(g.mean()), 4),
            "std": round(float(g.std()), 4),
            "min": round(float(g.min()), 4),
            "max": round(float(g.max()), 4),
            "per_layer_mean": [round(float(x), 4) for x in g.mean(dim=1)],
            "n_below_0.3": int((g < 0.3).sum()),
            "matrix": [[round(float(x), 4) for x in row] for row in g],
        },
        "wall_time_s": round(time.time() - t_start, 1),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    out_name = args.out or ("exp4_m1_gates_fixed.json" if args.question_style == "fixed" else "exp4_m1_gates.json")
    path = OUT / out_name
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== eval curve ===")
    for e in eval_curve:
        print(f"  step {e['step']:5d}  same={e['same_acc']:.3f}  bullet={e['bullet_acc']:.3f}")
    print(f"\ngates mean={g.mean():.3f} std={g.std():.3f} min={g.min():.3f} max={g.max():.3f} <0.3: {(g<0.3).sum().item()}")
    print(f"wall={payload['wall_time_s']}s\nsaved -> {path}")


if __name__ == "__main__":
    main()
