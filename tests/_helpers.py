"""测试辅助：构造一个确定性的 TinyBackend + SlotManager。"""

from __future__ import annotations

import torch

from docfa.backends.tiny import TinyConfig, TinyTransformer
from docfa.config import ManagerConfig
from docfa.manager import SlotManager
from docfa.trace import Tracer


def make_backend(seed: int = 0, n_layers: int = 2) -> TinyTransformer:
    torch.manual_seed(seed)
    return TinyTransformer(TinyConfig(n_layers=n_layers, n_heads=4, head_dim=16))


def make_manager(seed: int = 0, perturb_fusion: bool = True, **cfg_kwargs) -> SlotManager:
    torch.manual_seed(seed)
    backend = make_backend(seed)
    cfg = ManagerConfig(**cfg_kwargs)
    cfg.citation_prob_threshold = 0.0
    mgr = SlotManager(backend, cfg=cfg, tracer=Tracer())
    if perturb_fusion:
        # 零初始化 = 恒等；注入小扰动模拟"已训练"的读出门
        with torch.no_grad():
            for p in mgr.fusion.proj:
                p.weight.normal_(0, 0.02)
    return mgr


DOC_A = "2023 年研发费用为 1,284,530 千元，同比增长 12%，见第 3.2 节。"
DOC_B = "2022 年销售费用为 980,120 千元，同比下降 4%。"
