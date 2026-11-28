"""HuggingFace 后端适配器（Qwen2.5 / Llama-3.1 等 GQA + RoPE 模型）。

这一层把设计文档 §六 的 **MVP-A「重放式交叉读取」** 落到真实模型上：

  1. ``encode_document``：把文档单独前向一次，拿到逐层 KV（写进独立 cache）；
  2. ``forward_ids``：在主路径前向的每一层输出上挂 hook，做「query -> 文档 KV」
     的稠密读出并门控注入；
  3. 位置重基准：把 query 的 position_ids 平移到文档末尾（虚拟相邻）。

需要 ``transformers`` 与真实权重，**不在 CI 覆盖范围内**（本仓库的测试用 TinyBackend）。
首次接入真实模型时，请先跑 ``examples/check_hf_equivalence.py`` 校验：
同一文档两次编码的 KV 是否逐位一致（I2 的前提）。
"""

from __future__ import annotations

import hashlib
from typing import List, Optional, Sequence, Tuple

import torch

from ..reader import dense_cross_attention
from ..rope import apply_rope, build_rope_cache


def _iter_kv(cache):
    """兼容 transformers 4.x 的 tuple cache 与 5.x 的 Cache 对象。"""
    if cache is None:
        return []
    if hasattr(cache, "layers"):  # transformers >= 4.47 的 Cache 对象
        out = []
        for layer in cache.layers:
            k = getattr(layer, "keys", None)
            v = getattr(layer, "values", None)
            if k is None and hasattr(layer, "__getitem__"):
                k, v = layer[0], layer[1]
            out.append((k, v))
        return out
    return [(c[0], c[1]) for c in cache]


def rope_theta_of(config) -> float:
    """transformers 5.x 把 rope_theta 收到 ``rope_parameters`` 字典里。"""
    rp = getattr(config, "rope_parameters", None)
    if isinstance(rp, dict):
        for key in ("rope_theta", "theta"):
            if key in rp:
                return float(rp[key])
    return float(getattr(config, "rope_theta", 10000.0))


class HFBackend:
    """最小可用的 HF 适配器。真实训练/推理建议在此基础上接 vLLM 或自研 kernel。"""

    def __init__(self, model, tokenizer, device: str = "cuda", dtype=torch.float16) -> None:
        self.model = model.to(device=device, dtype=dtype)
        self.model.eval()
        self.tokenizer = tokenizer
        self.device = torch.device(device)
        self.dtype = dtype

        cfg = model.config
        self.d_model = int(cfg.hidden_size)
        self.num_layers = int(cfg.num_hidden_layers)
        self.n_kv_heads = int(getattr(cfg, "num_key_value_heads", cfg.num_attention_heads))
        self.head_dim = int(getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads))
        self._hooks = []

        # 与模型同 base 的 RoPE 表：K 由 HF 在内部旋转，Q 由 SlotReader 旋转，
        # 两者必须使用同一 rope_theta，否则"位置重基准"会失真。
        base = rope_theta_of(cfg)
        self._cos, self._sin = build_rope_cache(self.head_dim, 1 << 17, base=base)

    # ------------------------------------------------------------------
    @classmethod
    def from_pretrained(cls, name: str, device: str = "cuda", dtype=torch.float16):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            name, torch_dtype=dtype, trust_remote_code=True, attn_implementation="eager"
        )
        return cls(model, tok, device=device, dtype=dtype)

    # ------------------------------------------------------------------
    def tokenize(self, text: str) -> List[int]:
        return self.tokenizer(text, add_special_tokens=False)["input_ids"]

    def token_offsets(self, text: str) -> List[Tuple[int, int]]:
        enc = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        return [tuple(o) for o in enc["offset_mapping"]]

    @staticmethod
    def content_hash(text: str) -> str:
        return hashlib.sha1(text.encode("utf-8")).hexdigest()

    def embed(self, ids: Sequence[int]) -> torch.Tensor:
        t = torch.tensor([list(ids)], device=self.device)
        with torch.no_grad():
            return self.model.get_input_embeddings()(t)

    def rope_cache(self):
        return self._cos, self._sin

    # ------------------------------------------------------------------
    def encode_document(self, ids: Sequence[int]) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        t = torch.tensor([list(ids)], device=self.device)
        with torch.no_grad():
            out = self.model(input_ids=t, use_cache=True, output_hidden_states=False)
        kv = _iter_kv(out.past_key_values)
        return [(k.detach()[0].clone(), v.detach()[0].clone()) for k, v in kv]

    def doc_pi(self, ids: Sequence[int]) -> torch.Tensor:
        with torch.no_grad():
            emb = self.embed(ids).mean(dim=1)[0]
        return torch.nn.functional.normalize(emb.float(), dim=-1)

    def project_q(self, layer: int, h: torch.Tensor) -> torch.Tensor:
        attn = self.model.model.layers[layer].self_attn
        b, l, _ = h.shape
        q = attn.q_proj(h).view(b, l, -1, self.head_dim).transpose(1, 2)
        return q

    # ------------------------------------------------------------------
    def forward_ids(self, ids: Sequence[int], slot_hook=None):
        """主路径前向；slot_hook 通过 forward hook 挂在每个 decoder layer 上。

        注意：hook 的注入位置是 **layer 输出之后**（残差流），与设计文档一致。
        """
        self._clear_hooks()
        if slot_hook is not None:
            for i, layer in enumerate(self.model.model.layers):

                def make(i=i):
                    def fn(_module, _inputs, output):
                        h = output[0] if isinstance(output, tuple) else output
                        h = slot_hook(i, h)
                        if isinstance(output, tuple):
                            return (h,) + output[1:]
                        return h

                    return fn

                self._hooks.append(layer.register_forward_hook(make()))

        t = torch.tensor([list(ids)], device=self.device)
        with torch.no_grad():
            out = self.model(input_ids=t, use_cache=False)
        self._clear_hooks()
        return out.logits, None

    def _clear_hooks(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks = []
