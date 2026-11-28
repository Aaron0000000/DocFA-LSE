"""后端抽象：任何能"编码文档 -> 提供 KV、投影 Q、带 hook 前向"的模型都能接。

参考实现提供两个后端：

  * ``tiny.TinyBackend`` —— 纯 PyTorch 小模型，自包含、可 CPU 跑，用于验证机制；
  * ``hf.HFBackend`` —— Qwen2.5 / Llama-3.1 适配器，用于真实模型。

后端必须保证：同一 ``content_hash`` 两次 ``encode_document`` 产出**逐位相同**的 KV
（确定性内核 + 固定 dtype + 固定 shape），否则 I2/I3 无法审计。
"""

from __future__ import annotations

from typing import List, Optional, Protocol, Sequence, Tuple, runtime_checkable

import torch


@runtime_checkable
class Backend(Protocol):
    d_model: int
    num_layers: int
    n_kv_heads: int
    head_dim: int
    device: torch.device

    def tokenize(self, text: str) -> List[int]: ...

    def token_offsets(self, text: str) -> List[Tuple[int, int]]: ...

    def embed(self, ids: Sequence[int]) -> torch.Tensor: ...

    def encode_document(self, ids: Sequence[int]) -> List[Tuple[torch.Tensor, torch.Tensor]]: ...

    def doc_pi(self, ids: Sequence[int]) -> torch.Tensor: ...

    def project_q(self, layer: int, h: torch.Tensor) -> torch.Tensor: ...

    def forward_ids(self, ids: Sequence[int], slot_hook=None): ...

    def rope_cache(self) -> Tuple[torch.Tensor, torch.Tensor]: ...
