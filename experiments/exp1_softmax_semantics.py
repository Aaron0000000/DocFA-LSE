"""实验一：三种「多段注意力合并」到底算的是不是同一件事。

A 独立（本设计） : gA*O_A + gB*O_B           —— 各自 softmax，直接相加（不再归一化）
B 拼接            : softmax([z_A;z_B])[V_A;V_B] —— 共享分母
C LSE 合并        : (gA*e^{LSE_A}*O_A + gB*e^{LSE_B}*O_B) / (gA*e^{LSE_A} + gB*e^{LSE_B})

只做**数值**，不涉及模型。结果写 results/exp1_softmax_semantics.json。
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch

D = 4
N = 3
SQRT_D = math.sqrt(D)
OUT = Path(__file__).parent / "results"


def softmax(x: torch.Tensor) -> torch.Tensor:
    return torch.softmax(x, dim=-1)


def build(seed: int, scale_a: float = 1.0, scale_b: float = 1.0, same_k: bool = False):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(D, generator=g)
    ka = torch.randn(N, D, generator=g) * scale_a
    kb = ka.clone() if same_k else torch.randn(N, D, generator=g) * scale_b
    va = torch.randn(N, D, generator=g)
    vb = torch.randn(N, D, generator=g)
    return q, ka, kb, va, vb


def variants(q, ka, kb, va, vb, ga: float, gb: float):
    za = q @ ka.T / SQRT_D
    zb = q @ kb.T / SQRT_D
    oa = softmax(za) @ va
    ob = softmax(zb) @ vb

    a = ga * oa + gb * ob

    p_ab = softmax(torch.cat([za, zb]))
    b = p_ab @ torch.cat([va, vb])

    lse_a, lse_b = torch.logsumexp(za, dim=-1), torch.logsumexp(zb, dim=-1)
    m = torch.maximum(lse_a, lse_b)
    wa = ga * torch.exp(lse_a - m)
    wb = gb * torch.exp(lse_b - m)
    c = (wa * oa + wb * ob) / (wa + wb)

    return {
        "A": a,
        "B": b,
        "C": c,
        "Oa": oa,
        "Ob": ob,
        "Za": float(torch.exp(lse_a)),
        "Zb": float(torch.exp(lse_b)),
        "mass_A": float(ga / (ga + gb)) if (ga + gb) > 0 else float("nan"),
        "mass_B": float(p_ab[:N].sum()),
        "mass_C": float(wa / (wa + wb)),
    }


def rel(x: torch.Tensor, y: torch.Tensor) -> float:
    return float((x - y).norm() / y.norm().clamp_min(1e-12))


def cos(x: torch.Tensor, y: torch.Tensor) -> float:
    return float(torch.nn.functional.cosine_similarity(x, y, dim=0))


CASES = [
    dict(name="C1_equal_scale", ga=1.0, gb=1.0, scale_a=1.0, scale_b=1.0),
    dict(name="C2_Z_imbalance", ga=1.0, gb=1.0, scale_a=3.0, scale_b=1.0),
    dict(name="C3_gated", ga=0.9, gb=0.3, scale_a=1.0, scale_b=1.0),
    dict(name="C4_A_off", ga=0.0, gb=1.0, scale_a=1.0, scale_b=1.0),
    dict(name="C5_equal_Z", ga=1.0, gb=1.0, scale_a=1.0, scale_b=1.0, same_k=True),
]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    detail = {}

    for i, case in enumerate(CASES):
        q, ka, kb, va, vb = build(
            seed=100 + i,
            scale_a=case.get("scale_a", 1.0),
            scale_b=case.get("scale_b", 1.0),
            same_k=case.get("same_k", False),
        )
        r = variants(q, ka, kb, va, vb, case["ga"], case["gb"])
        A, B, C = r["A"], r["B"], r["C"]

        row = {
            "case": case["name"],
            "g": [case["ga"], case["gb"]],
            "Z_A": round(r["Za"], 4),
            "Z_B": round(r["Zb"], 4),
            "mass_A": {"A": round(r["mass_A"], 4), "B": round(r["mass_B"], 4), "C": round(r["mass_C"], 4)},
            "rel_A_vs_B": round(rel(A, B), 6),
            "rel_A_vs_C": round(rel(A, C), 6),
            "rel_B_vs_C": round(rel(B, C), 8),
            "cos_A_B": round(cos(A, B), 6),
            "cos_A_C": round(cos(A, C), 6),
            "norm_A": round(float(A.norm()), 6),
            "norm_B": round(float(B.norm()), 6),
            "norm_C": round(float(C.norm()), 6),
            "ratio_A_over_C": round(float(A.norm() / C.norm().clamp_min(1e-12)), 6),
        }
        rows.append(row)
        detail[case["name"]] = {
            "A": [round(float(x), 6) for x in A],
            "B": [round(float(x), 6) for x in B],
            "C": [round(float(x), 6) for x in C],
            "Oa": [round(float(x), 6) for x in r["Oa"]],
            "Ob": [round(float(x), 6) for x in r["Ob"]],
            "prob_A_B": [round(float(x), 6) for x in r["B"]],
        }

        print(f"\n[{case['name']}]  g={case['ga'], case['gb']}  Z_A={r['Za']:.3f} Z_B={r['Zb']:.3f}")
        print(f"  A = {row['A'] if False else [round(float(x),4) for x in A]}")
        print(f"  B = {[round(float(x),4) for x in B]}")
        print(f"  C = {[round(float(x),4) for x in C]}")
        print(f"  mass(A段)  A:{r['mass_A']:.4f}  B:{r['mass_B']:.4f}  C:{r['mass_C']:.4f}")
        print(f"  rel  A~B={row['rel_A_vs_B']:.4f}  A~C={row['rel_A_vs_C']:.4f}  B~C={row['rel_B_vs_C']:.2e}")
        print(f"  cos  A·B={row['cos_A_B']:.4f}  A·C={row['cos_A_C']:.4f}   |A|/|C|={row['ratio_A_over_C']:.4f}")

    payload = {"setting": {"d": D, "n_per_slot": N, "head": 1}, "rows": rows, "vectors": detail}
    path = OUT / "exp1_softmax_semantics.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nsaved -> {path}")


if __name__ == "__main__":
    main()
