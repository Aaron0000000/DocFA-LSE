"""真实模型接入前的第一道校验：同一文档两次编码的 KV 是否逐位一致。

I2/I3 的前提是「同一 content_hash ⇒ 逐位相同的 KV」。浮点内核、动态 batch、
不同 dtype 都可能破坏它，所以在把 ``HFBackend`` 接到主流程之前先跑这个。

用法：

    python examples/check_hf_equivalence.py --model Qwen/Qwen2.5-0.5B-Instruct
    python examples/check_hf_equivalence.py --model Qwen/Qwen2.5-0.5B-Instruct --device cpu --dtype float32

需要网络下载权重（约 1GB / 0.5B 模型）与 `transformers>=4.40`。
"""

from __future__ import annotations

import argparse
import sys
import time

import torch

from docfa.backends.hf import HFBackend


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--repeat", type=int, default=3)
    args = ap.parse_args()

    dtype = getattr(torch, args.dtype)
    print(f"loading {args.model} on {args.device} ({args.dtype}) ...")
    t0 = time.time()
    backend = HFBackend.from_pretrained(args.model, device=args.device, dtype=dtype)
    print(f"loaded in {time.time() - t0:.1f}s, layers={backend.num_layers}, d_model={backend.d_model}")

    text = "2023 年研发费用为 1,284,530 千元，同比增长 12%。\n" + "背景段落：本报告经审计。" * 30
    ids = backend.tokenize(text)
    print(f"doc tokens = {len(ids)}")

    runs = [backend.encode_document(ids) for _ in range(args.repeat)]
    max_diff = 0.0
    for other in runs[1:]:
        for (k0, v0), (k1, v1) in zip(runs[0], other):
            max_diff = max(max_diff, float((k0 - k1).abs().max()), float((v0 - v1).abs().max()))

    kv_bytes = sum(
        k.numel() * k.element_size() + v.numel() * v.element_size() for k, v in runs[0]
    )
    print(f"KV footprint = {kv_bytes / 1024**2:.1f} MB  ({kv_bytes / len(ids) / 1024:.1f} KB/token)")

    t1 = time.time()
    backend.encode_document(ids)
    print(f"encode latency = {time.time() - t1:.3f}s")

    ok = max_diff == 0.0
    print(f"[{'PASS' if ok else 'FAIL'}] bitwise identical across {args.repeat} runs, max|Δ| = {max_diff:.3e}")
    if not ok:
        print("  提示：关掉非确定性 kernel（CUBLAS_WORKSPACE_CONFIG=:4096:8）、固定 batch/shape 后再试。")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
