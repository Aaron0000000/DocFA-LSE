"""可观测性：槽轨迹（slot trace）。见设计文档 §3.8 / §6.1。

没有 trace 就无法证明"真的读了"，也无法在出问题时归因到具体环节。
事件类型：ingest / activate / skim / read / skip / freeze / thaw / archive /
          cite / dedupe / degrade / arbitrate
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class TraceEvent:
    step: int
    kind: str
    slot_id: str = ""
    detail: Dict[str, Any] = field(default_factory=dict)


class Tracer:
    def __init__(self, path: Optional[str] = None) -> None:
        self.events: List[TraceEvent] = []
        self.path = Path(path) if path else None

    def emit(self, step: int, kind: str, slot_id: str = "", **detail: Any) -> TraceEvent:
        ev = TraceEvent(step=step, kind=kind, slot_id=slot_id, detail=detail)
        self.events.append(ev)
        return ev

    def filter(self, kind: str) -> List[TraceEvent]:
        return [e for e in self.events if e.kind == kind]

    def slot_events(self, slot_id: str) -> List[TraceEvent]:
        return [e for e in self.events if e.slot_id == slot_id]

    def summary(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for e in self.events:
            out[e.kind] = out.get(e.kind, 0) + 1
        return out

    def to_jsonl(self, path: Optional[str] = None) -> str:
        target = Path(path) if path else self.path
        if target is None:
            raise ValueError("no path given for to_jsonl")
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as f:
            for e in self.events:
                f.write(json.dumps(asdict(e), ensure_ascii=False) + "\n")
        return str(target)

    def clear(self) -> None:
        self.events.clear()
