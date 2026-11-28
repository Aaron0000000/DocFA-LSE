"""自包含的小型 Transformer 后端（纯 PyTorch，可在 CPU 上跑）。

它的作用不是"效果好"，而是让机制**可执行、可断言**：

  * GQA + RoPE + 因果掩码，结构与 Qwen2.5 / Llama-3.1 同构；
  * ``encode_document`` 把一篇文档编码成逐层 KV（K 已按文档内部位置旋转）；
  * ``forward_ids`` 支持 ``slot_hook``，在每层注意力之后注入槽读出。

真实实验请换 ``hf.HFBackend``。
"""

from __future__ import annotations

import hashlib
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from ..reader import dense_cross_attention
from ..rope import apply_rope, build_rope_cache


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = x.pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return x * n * self.weight


class TinyConfig:
    def __init__(
        self,
        vocab_size: int = 512,
        n_heads: int = 4,
        head_dim: int = 16,
        n_layers: int = 2,
        n_kv_heads: Optional[int] = None,
        max_pos: int = 4096,
        pi_dim: int = 64,
    ) -> None:
        self.vocab_size = vocab_size
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.d_model = n_heads * head_dim
        self.n_layers = n_layers
        self.n_kv_heads = n_kv_heads or max(1, n_heads // 2)
        self.max_pos = max_pos
        self.pi_dim = pi_dim
        self.mlp_ratio = 4


class _Attn(nn.Module):
    def __init__(self, cfg: TinyConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.q_proj = nn.Linear(d, cfg.n_heads * cfg.head_dim, bias=False)
        self.k_proj = nn.Linear(d, cfg.n_kv_heads * cfg.head_dim, bias=False)
        self.v_proj = nn.Linear(d, cfg.n_kv_heads * cfg.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.n_heads * cfg.head_dim, d, bias=False)

    def forward(self, x, cos, sin, cache=None, use_cache: bool = False):
        b, l, _ = x.shape
        cfg = self.cfg
        q = self.q_proj(x).view(b, l, cfg.n_heads, cfg.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, l, cfg.n_kv_heads, cfg.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, l, cfg.n_kv_heads, cfg.head_dim).transpose(1, 2)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if cache is not None:
            k = torch.cat([cache[0], k], dim=2)
            v = torch.cat([cache[1], v], dim=2)
        new_cache = (k, v) if use_cache else None

        out, _ = dense_cross_attention(q, k, v, causal=(l > 1))
        out = out.transpose(1, 2).reshape(b, l, cfg.n_heads * cfg.head_dim)
        return self.o_proj(out), new_cache


class _Block(nn.Module):
    def __init__(self, cfg: TinyConfig) -> None:
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = _Attn(cfg)
        self.norm2 = RMSNorm(cfg.d_model)
        self.mlp = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model * cfg.mlp_ratio),
            nn.GELU(),
            nn.Linear(cfg.d_model * cfg.mlp_ratio, cfg.d_model),
        )

    def forward(self, x, cos, sin, cache=None, use_cache: bool = False):
        a, new_cache = self.attn(self.norm1(x), cos, sin, cache=cache, use_cache=use_cache)
        x = x + a
        x = x + self.mlp(self.norm2(x))
        return x, new_cache


class TinyTransformer(nn.Module):
    def __init__(self, cfg: Optional[TinyConfig] = None, device=None) -> None:
        super().__init__()
        self.cfg = cfg or TinyConfig()
        self.device = torch.device(device) if device is not None else torch.device("cpu")

        self.tok_emb = nn.Embedding(self.cfg.vocab_size, self.cfg.d_model)
        self.blocks = nn.ModuleList([_Block(self.cfg) for _ in range(self.cfg.n_layers)])
        self.norm = RMSNorm(self.cfg.d_model)
        self.lm_head = nn.Linear(self.cfg.d_model, self.cfg.vocab_size, bias=False)
        self.pi_proj = nn.Linear(self.cfg.d_model, self.cfg.pi_dim)

        cos, sin = build_rope_cache(self.cfg.head_dim, self.cfg.max_pos)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.to(self.device)

    # ------------------------------------------------------------------
    def forward(
        self,
        ids: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        cache: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        slot_hook=None,
        use_cache: bool = False,
    ):
        x = self.tok_emb(ids) if inputs_embeds is None else inputs_embeds
        b, l, _ = x.shape
        pos = torch.arange(l, device=x.device)
        cos = self.rope_cos[pos].to(x.dtype).unsqueeze(0).unsqueeze(1)
        sin = self.rope_sin[pos].to(x.dtype).unsqueeze(0).unsqueeze(1)

        new_cache: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for i, blk in enumerate(self.blocks):
            x, kv = blk(x, cos, sin, cache=cache[i] if cache is not None else None, use_cache=use_cache)
            if slot_hook is not None:
                x = slot_hook(i, x)  # <- 槽读出在这里注入（每层一次）
            if use_cache:
                new_cache.append(kv)

        return self.lm_head(self.norm(x)), (new_cache if use_cache else None)

    # ------------------------------------------------------------------
    # Backend 协议
    # ------------------------------------------------------------------
    @property
    def d_model(self) -> int:
        return self.cfg.d_model

    @property
    def num_layers(self) -> int:
        return self.cfg.n_layers

    @property
    def n_kv_heads(self) -> int:
        return self.cfg.n_kv_heads

    @property
    def head_dim(self) -> int:
        return self.cfg.head_dim

    def rope_cache(self):
        return self.rope_cos, self.rope_sin

    def tokenize(self, text: str) -> List[int]:
        if not text:
            return [1]
        return [(ord(c) * 31 + 7) % (self.cfg.vocab_size - 1) + 1 for c in text]

    def token_offsets(self, text: str) -> List[Tuple[int, int]]:
        return [(i, i + 1) for i in range(len(text))]

    @staticmethod
    def content_hash(text: str) -> str:
        return hashlib.sha1(text.encode("utf-8")).hexdigest()

    def embed(self, ids: Sequence[int]) -> torch.Tensor:
        t = torch.tensor([list(ids)], dtype=torch.long, device=self.device)
        return self.tok_emb(t)

    def encode_document(self, ids: Sequence[int]) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        """确定性编码：固定 shape、固定 dtype、无 dropout。

        返回逐层 (K, V)，形状 [n_kv_heads, n_tokens, head_dim]，K 已旋转。
        """
        t = torch.tensor([list(ids)], dtype=torch.long, device=self.device)
        with torch.no_grad():
            _, cache = self.forward(ids=t, use_cache=True)
        return [(k.detach()[0].clone(), v.detach()[0].clone()) for k, v in cache]

    def doc_pi(self, ids: Sequence[int]) -> torch.Tensor:
        with torch.no_grad():
            emb = self.embed(ids).mean(dim=1)
            pi = self.pi_proj(emb)[0]
        return F.normalize(pi, dim=-1)

    def project_q(self, layer: int, h: torch.Tensor) -> torch.Tensor:
        blk = self.blocks[layer]
        q = blk.attn.q_proj(blk.norm1(h))
        b, l, _ = h.shape
        return q.view(b, l, self.cfg.n_heads, self.cfg.head_dim).transpose(1, 2)

    def forward_ids(self, ids: Sequence[int], slot_hook=None):
        t = torch.tensor([list(ids)], dtype=torch.long, device=self.device)
        return self.forward(ids=t, slot_hook=slot_hook, use_cache=False)


# 语义别名：它就是一个可用的 Backend 实现
TinyBackend = TinyTransformer
