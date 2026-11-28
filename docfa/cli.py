"""命令行入口：`python -m docfa.cli demo` / `python -m docfa.cli invariants`。

demo 用一个自包含的 TinyBackend 走完一条完整链路：
入库 -> 编码 -> 激活 -> 稠密读出 -> 引用 -> 冻结 -> 再次问答 -> 唤醒。
"""

from __future__ import annotations

import argparse
import sys

import torch

from .backends.tiny import TinyConfig, TinyTransformer
from .config import ManagerConfig
from .eval import runner
from .eval.synthetic import build_dataset
from .manager import SlotManager
from .trace import Tracer


def _hr(title: str) -> None:
    print()
    print("=" * 78)
    print(title)
    print("=" * 78)


def _show_cites(res, mgr) -> None:
    if not res.citations:
        print("  (no citations above threshold)")
        return
    # 每个 (槽, 文档位置) 只保留最高概率，按概率排序
    best = {}
    for c in res.citations:
        key = (c.slot_id, c.doc_pos)
        if key not in best or c.prob > best[key].prob:
            best[key] = c
    for c in sorted(best.values(), key=lambda x: -x.prob)[:6]:
        slot = mgr.store.get(c.slot_id)
        snippet = slot.text[c.doc_pos : c.doc_pos + 18] if slot else "?"
        print(f"  cite {c.slot_id[-4:]} doc_pos={c.doc_pos:4d} p={c.prob:.4f} -> {snippet!r}")
    print(f"  ({len(best)} unique cited spans)")


def demo(seed: int = 0) -> int:
    torch.manual_seed(seed)
    backend = TinyTransformer(TinyConfig(n_layers=2, n_heads=4, head_dim=16))
    cfg = ManagerConfig()
    cfg.citation_prob_threshold = 0.0
    mgr = SlotManager(backend, cfg=cfg, tracer=Tracer())

    # 真实训练前，融合权重是零初始化（恒等）。这里注入一个小扰动，
    # 模拟"已经训练过、读出门非零"的状态，否则看不出读出效果。
    with torch.no_grad():
        for p in mgr.fusion.proj:
            p.weight.normal_(0, 0.02)

    ex = build_dataset(2, seed=seed)[0]

    _hr("1) 入库：编码一次 + 封存（I2 写保护）")
    a = mgr.ingest(ex.doc, doc_id="A", trust_level=0.9)
    b = mgr.ingest(ex.distractors[0], doc_id="B", trust_level=0.4)
    for s in (a, b):
        print(" ", s.report())
    print("  memory:", mgr.store.memory_report())

    _hr("2) turn：用户显式引用 A -> 强制 M2 全量稠密读")
    res = mgr.turn(ex.question, explicit=["A"])
    print("  question:", ex.question)
    print("  active:", res.active_slots, " frozen:", res.frozen_slots)
    print("  gates (per layer):", res.gates)
    print("  decisions:", [(sid, d.action, d.reason) for sid, d in res.decisions])
    _show_cites(res, mgr)
    print("  coverage (I3):", mgr.reader.attended, " n_tokens:", a.meta.n_tokens)

    _hr("3) 冻结：F5 答案闭环 -> 量化 + 迁出 + 写保护")
    mgr.freeze(a, "F5 answer closed")
    print(" ", a.report())

    _hr("4) I1 校验：冻结槽对主路径的影响必须严格为 0")
    print(" ", runner.frozen_zero_impact(mgr, "hello world"))

    _hr("5) 下一轮问 B：A 保持冻结，B 被读出")
    res2 = mgr.turn("干扰公司0 的营业成本是多少？", explicit=["B"])
    print("  active:", res2.active_slots, " frozen:", res2.frozen_slots)
    print("  A report:", a.report())
    _show_cites(res2, mgr)

    _hr("6) R1 唤醒：再次引用 A")
    res3 = mgr.turn(ex.question, explicit=["A"])
    print("  active:", res3.active_slots, " tier:", a.wake_tier.value, " state:", a.state.value)

    _hr("7) trace 摘要")
    print(" ", mgr.tracer.summary())
    print(" ", mgr.store.memory_report())
    return 0


def invariants(seed: int = 0) -> int:
    torch.manual_seed(seed)
    backend = TinyTransformer(TinyConfig(n_layers=2, n_heads=4, head_dim=16))
    mgr = SlotManager(backend, cfg=ManagerConfig(citation_prob_threshold=0.0), tracer=Tracer())
    with torch.no_grad():
        for p in mgr.fusion.proj:
            p.weight.normal_(0, 0.02)

    ok = True

    # I2
    doc = "2023 年研发费用为 1,284,530 千元，同比增长 12%。"
    slot = mgr.ingest(doc, doc_id="A")
    try:
        slot.set_kv([])
        print("[I2] FAIL: sealed slot accepted a write")
        ok = False
    except Exception as e:  # noqa: BLE001
        print(f"[I2] PASS: {type(e).__name__}")

    # I3
    mgr.turn("研发费用是多少？", explicit=["A"])
    covered = mgr.reader.attended.get(slot.meta.slot_id, -1)
    i3 = covered == slot.meta.n_tokens
    print(f"[I3] {'PASS' if i3 else 'FAIL'}: attended={covered} n_tokens={slot.meta.n_tokens}")
    ok = ok and i3

    # I1
    mgr.freeze(slot, "invariant check")
    mgr.reader.reset()
    report = runner.frozen_zero_impact(mgr, "hello world")
    i1 = report["bitwise_identical"] and report["reads_during_frozen_turn"] == 0
    print(f"[I1] {'PASS' if i1 else 'FAIL'}: {report}")
    ok = ok and i1

    return 0 if ok else 1


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            pass

    parser = argparse.ArgumentParser(prog="docfa")
    sub = parser.add_subparsers(dest="cmd")
    d = sub.add_parser("demo")
    d.add_argument("--seed", type=int, default=0)
    i = sub.add_parser("invariants")
    i.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    if args.cmd == "invariants":
        return invariants(args.seed)
    return demo(getattr(args, "seed", 0))


if __name__ == "__main__":
    raise SystemExit(main())
