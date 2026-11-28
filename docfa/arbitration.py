"""多槽仲裁：把「比证据」从注意力里拿出来。见设计文档 §3.7 / §5.2。

per-slot softmax 解决了干扰，但代价是两篇文档无法在同一个 softmax 里"比较"。
所以比较被上移成一个显式阶段：

    抽取 -> 检测冲突 -> 仲裁 -> 呈现 -> 记录

仲裁优先级：trust_level > version > pinned > retrieval > 判为「真冲突」。
真冲突必须**显式呈现**给用户（双引用），禁止静默取平均或取其一。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple


@dataclass
class Claim:
    """一条「实体-属性-值-出处」断言。"""

    slot_id: str
    entity: str
    attribute: str
    value: str
    span: str = ""
    trust: float = 0.5
    version: int = 1
    pinned: bool = False
    retrieval: float = 0.0

    def key(self) -> Tuple[str, str]:
        return (self.entity.strip(), self.attribute.strip())


@dataclass
class Conflict:
    entity: str
    attribute: str
    claims: List[Claim]
    kind: str  # value_conflict | version_conflict


@dataclass
class Resolution:
    kind: str  # consistent | resolved | unresolved
    chosen: Optional[Claim] = None
    rationale: str = ""
    presented: List[Claim] = field(default_factory=list)


def _norm(v: str) -> str:
    return v.replace(",", "").replace("，", "").replace(" ", "").strip().lower()


def detect(claims: Sequence[Claim]) -> List[Conflict]:
    groups: Dict[Tuple[str, str], List[Claim]] = {}
    for c in claims:
        groups.setdefault(c.key(), []).append(c)

    conflicts: List[Conflict] = []
    for (entity, attribute), group in groups.items():
        if len({_norm(c.value) for c in group}) > 1:
            versions = {c.version for c in group}
            kind = "version_conflict" if len(versions) > 1 else "value_conflict"
            conflicts.append(Conflict(entity, attribute, list(group), kind))
    return conflicts


def resolve(conflict: Conflict) -> Resolution:
    claims = sorted(
        conflict.claims,
        key=lambda c: (c.trust, c.version, c.pinned, c.retrieval),
        reverse=True,
    )
    best = claims[0]
    rest = claims[1:]
    if not rest:
        return Resolution("consistent", best, "single claim")

    second = rest[0]
    if best.trust > second.trust + 1e-9:
        return Resolution("resolved", best, f"trust {best.trust:.2f} > {second.trust:.2f}")
    if best.version > second.version:
        return Resolution("resolved", best, f"version {best.version} > {second.version}")
    if best.pinned and not second.pinned:
        return Resolution("resolved", best, "pinned source")
    if best.retrieval > second.retrieval + 0.05:
        return Resolution("resolved", best, f"retrieval {best.retrieval:.2f}")

    return Resolution(
        "unresolved",
        None,
        "no claim dominates: present both to the user with dual citations",
        presented=list(conflict.claims),
    )


def arbitrate(claims: Sequence[Claim]) -> List[Tuple[Conflict, Resolution]]:
    return [(c, resolve(c)) for c in detect(claims)]
