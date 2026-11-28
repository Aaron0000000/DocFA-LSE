"""机制级实验入口：不需要训练权重，就能验证三条不变量与干扰隔离。

真实任务指标（数值 EM / span F1）需要真实模型与数据，见设计文档 §五 实验矩阵。
这里只做**可以确定性判定**的部分：

  * I1：冻结槽对输出的影响是否严格为 0
  * I3：读出的 token 覆盖是否等于文档全量
  * 干扰 KL：加/无关文档时输出分布是否变化
  * 覆盖率：每层是否每个激活槽都被读到
"""

from __future__ import annotations

from typing import Dict, List

import torch

from .metrics import kl_divergence


def zero_scores(manager) -> Dict[str, tuple]:
    """把所有槽的检索分压到 0，确保本轮不会被规则层激活。"""
    return {s.meta.slot_id: (0.0, 1.0) for s in manager.store.all()}


def interference_kl(manager, text: str) -> float:
    base = manager.baseline_logits(text)
    manager.reader.reset()
    res = manager.turn(text, retrieval_scores=zero_scores(manager))
    return kl_divergence(base, res.logits)


def coverage_report(manager) -> Dict[str, dict]:
    return {
        sid: {
            "attended": manager.reader.attended.get(sid, 0),
            "n_tokens": manager.store.get(sid).meta.n_tokens,
            "exact": manager.reader.attended.get(sid, -1) == manager.store.get(sid).meta.n_tokens,
        }
        for sid in manager.reader.attended
    }


def frozen_zero_impact(manager, text: str) -> dict:
    """I1 的可测形式：冻结后，logits 与「没有这份文档」逐位相同。"""
    base = manager.baseline_logits(text)
    manager.reader.reset()
    res = manager.turn(text, retrieval_scores=zero_scores(manager))
    same = torch.equal(base, res.logits)
    diff = (
        float((base - res.logits).detach().abs().max())
        if base.shape == res.logits.shape
        else float("inf")
    )
    return {
        "bitwise_identical": same,
        "max_abs_diff": diff,
        "reads_during_frozen_turn": manager.reader.calls,
    }


def run_mechanism_report(manager, text: str) -> List[str]:
    lines = []
    for sid, row in coverage_report(manager).items():
        lines.append(
            f"[I3] {sid}: attended={row['attended']} n_tokens={row['n_tokens']} exact={row['exact']}"
        )
    frozen = frozen_zero_impact(manager, text)
    lines.append(
        f"[I1] bitwise_identical={frozen['bitwise_identical']} "
        f"max_abs_diff={frozen['max_abs_diff']:.3e} reads={frozen['reads_during_frozen_turn']}"
    )
    lines.append(f"[KL] interference={interference_kl(manager, text):.3e}")
    return lines
