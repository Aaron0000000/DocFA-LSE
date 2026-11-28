"""DocFA-v2：文档独立精确编码的强读出适配器（严格满足 I1 / I2 / I3）。

设计要点：
1. 基座权重 100% 冻结，文档用冻结基座单独前向编码一次、封存逐层 KV（I2）；
2. 冻结/关闭槽时不挂载任何 hook，主路径输出与无文档逐位一致（I1）；
3. 读出侧对文档全部 token 做精确全量稠密 softmax（原生 bf16 SDPA + enable_gqa=True），
   零稀疏、零 top-k 丢弃（I3）；
4. 相比 v1（仅 336 个静态标量），v2 在每层升级为四个轻量组件（总计 ~3.28M 参数，0.21% 基座规模）：
   - Read-side Q LoRA (rank r)：适配如何查询独立编码的文档 KV；
   - Learnable Null Key (k_null, v_null=0)：Softmax-1 机制，让无匹配/无答案时概率自然落到零向量；
   - Query-Dependent 逐头门控 g(h) = g_base + g_proj(h)：随当前隐状态动态决定每头读出强度与符号；
   - Read-side O LoRA (rank r)：与冻结基座 o_proj 并联，把读出信息无冲突写回注意力输出。
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from docfa.backends.hf import _iter_kv
from docfa.rope import apply_rope


class DocFAv2LayerAdapter(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int, head_dim: int, rank: int = 16, init_gate: float = 1.0):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.rank = rank

        # 1. Read-side Q LoRA
        self.q_A = nn.Linear(d_model, rank, bias=False)
        self.q_B = nn.Linear(rank, d_model, bias=False)
        nn.init.normal_(self.q_A.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.q_B.weight)

        # 2. Read-side O LoRA
        self.o_A = nn.Linear(d_model, rank, bias=False)
        self.o_B = nn.Linear(rank, d_model, bias=False)
        nn.init.normal_(self.o_A.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.o_B.weight)

        # 3. Query-dependent signed per-head gate (warm-started at init_gate so step-0 grad != 0)
        self.g_base = nn.Parameter(torch.full((n_heads,), float(init_gate)))
        self.g_proj = nn.Linear(d_model, n_heads, bias=False)
        nn.init.zeros_(self.g_proj.weight)

        # 4. Learnable Null Key for Softmax-1 (v_null = 0)
        self.k_null = nn.Parameter(torch.zeros(1, n_kv_heads, 1, head_dim))


class DocFAv2Bank(nn.Module):
    def __init__(
        self,
        n_layers: int,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        head_dim: int,
        rank: int = 16,
        init_gate: float = 1.0,
    ):
        super().__init__()
        self.config = {
            "n_layers": n_layers,
            "d_model": d_model,
            "n_heads": n_heads,
            "n_kv_heads": n_kv_heads,
            "head_dim": head_dim,
            "rank": rank,
            "init_gate": init_gate,
        }
        self.layers = nn.ModuleList(
            [DocFAv2LayerAdapter(d_model, n_heads, n_kv_heads, head_dim, rank=rank, init_gate=init_gate) for _ in range(n_layers)]
        )

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def param_groups(self, lr_lora: float = 1e-3, lr_gate: float = 5e-3, weight_decay: float = 0.01):
        lora_params, gate_params = [], []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if name.endswith("g_base") or name.endswith("k_null"):
                gate_params.append(p)
            else:
                lora_params.append(p)
        return [
            {"params": lora_params, "lr": lr_lora, "weight_decay": weight_decay},
            {"params": gate_params, "lr": lr_gate, "weight_decay": 0.0},
        ]


def encode_doc_kv_bf16(
    backend,
    text: str,
    dev: str = "cuda",
    store_device: str = "cpu",
) -> Tuple[List[Tuple[torch.Tensor, torch.Tensor]], int]:
    """用冻结基座单独前向编码文档一次，返回 (逐层 bf16 (K, V) 列表, n_tokens)。"""
    ids = backend.tokenize(text)
    with torch.no_grad():
        out = backend.model(input_ids=torch.tensor([ids], device=dev), use_cache=True)
    kv = []
    for k, v in _iter_kv(out.past_key_values):
        # 形状 [1, H_kv, L_doc, dh]
        kv.append((k.detach().to(dtype=torch.bfloat16, device=store_device).clone(), v.detach().to(dtype=torch.bfloat16, device=store_device).clone()))
    return kv, len(ids)


def move_kv(kv: List[Tuple[torch.Tensor, torch.Tensor]], dev: str) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    if kv[0][0].device.type == torch.device(dev).type:
        return kv
    return [(k.to(dev, non_blocking=True), v.to(dev, non_blocking=True)) for k, v in kv]


def make_v2_hooks(
    backend,
    kv_gpu: List[Tuple[torch.Tensor, torch.Tensor]],
    n_doc_tokens: int,
    cos: torch.Tensor,
    sin: torch.Tensor,
    adapter_bank: DocFAv2Bank,
    pos_state: Optional[dict] = None,
):
    """挂在每层 self_attn 上的 DocFA-v2 全量稠密 SDPA 读出 hook。"""
    model = backend.model
    dh = backend.head_dim
    H = backend.d_model // dh
    handles = []

    for layer_idx in range(backend.num_layers):
        attn = model.model.layers[layer_idx].self_attn
        adapter = adapter_bank.layers[layer_idx]
        k_doc, v_doc = kv_gpu[layer_idx]  # [1, H_kv, L_doc, dh], bf16

        def hook(module, args, kwargs, output, attn=attn, adapter=adapter, k_doc=k_doc, v_doc=v_doc):
            h_in = kwargs.get("hidden_states") if kwargs else None
            if h_in is None:
                h_in = args[0]
            b, l, _ = h_in.shape
            h32 = h_in.float()

            # 1. Read-side Q (frozen base q_proj + LoRA; no torch.no_grad so gradients flow across layers via h_in)
            q_base = attn.q_proj(h_in)
            q_delta = adapter.q_B(adapter.q_A(h32))
            q = (q_base.float() + q_delta).view(b, l, H, dh).transpose(1, 2)  # [b, H, l, dh], fp32

            # 2. RoPE rebasing to anchor = n_doc_tokens + offset
            anchor = n_doc_tokens + (pos_state["pos"] if pos_state is not None else 0)
            pos = torch.arange(anchor, anchor + l, device=h_in.device)
            c = cos[pos].unsqueeze(0).unsqueeze(1)
            s = sin[pos].unsqueeze(0).unsqueeze(1)
            q_rot = apply_rope(q, c, s).to(torch.bfloat16)

            # 3. Full dense exact softmax over ALL doc tokens + 1 learnable null key (v_null=0)
            k_null = adapter.k_null.to(dtype=torch.bfloat16).expand(b, -1, -1, -1)
            v_null = torch.zeros_like(k_null)
            k_ext = torch.cat([k_doc.expand(b, -1, -1, -1), k_null], dim=2)
            v_ext = torch.cat([v_doc.expand(b, -1, -1, -1), v_null], dim=2)

            o = F.scaled_dot_product_attention(q_rot, k_ext, v_ext, is_causal=False, enable_gqa=True)  # [b, H, l, dh]

            # 4. Query-dependent signed per-head gate
            g = adapter.g_base.view(1, 1, H) + adapter.g_proj(h32)  # [b, l, H]
            o_gated = o.float() * g.transpose(1, 2).unsqueeze(-1)  # [b, H, l, dh]
            o_flat = o_gated.transpose(1, 2).reshape(b, l, H * dh)

            # 5. Frozen base o_proj + Read-side O LoRA
            delta_base = F.linear(o_flat.to(attn.o_proj.weight.dtype), attn.o_proj.weight.detach()).float()
            delta_lora = adapter.o_B(adapter.o_A(o_flat))
            delta = delta_base + delta_lora

            out = output[0] if isinstance(output, (tuple, list)) else output
            out = out + delta.to(out.dtype)
            return (out,) + tuple(output[1:]) if isinstance(output, (tuple, list)) else out

        handles.append(attn.register_forward_hook(hook, with_kwargs=True))
    return handles


def make_v1_sdpa_hooks(
    backend,
    kv_gpu: List[Tuple[torch.Tensor, torch.Tensor]],
    n_doc_tokens: int,
    cos: torch.Tensor,
    sin: torch.Tensor,
    gate_matrix: torch.Tensor,
    pos_state: Optional[dict] = None,
):
    """DocFA-v1（336 静态逐头权重）的原生 SDPA 全量稠密等价实现，用于长文档快速评测。"""
    model = backend.model
    dh = backend.head_dim
    H = backend.d_model // dh
    handles = []

    for layer_idx in range(backend.num_layers):
        attn = model.model.layers[layer_idx].self_attn
        k_doc, v_doc = kv_gpu[layer_idx]
        g_layer = gate_matrix[layer_idx].view(1, H, 1, 1)

        def hook(module, args, kwargs, output, attn=attn, k_doc=k_doc, v_doc=v_doc, g_layer=g_layer):
            h_in = kwargs.get("hidden_states") if kwargs else None
            if h_in is None:
                h_in = args[0]
            b, l, _ = h_in.shape
            q = attn.q_proj(h_in).view(b, l, H, dh).transpose(1, 2).float()
            anchor = n_doc_tokens + (pos_state["pos"] if pos_state is not None else 0)
            pos = torch.arange(anchor, anchor + l, device=h_in.device)
            q_rot = apply_rope(q, cos[pos].unsqueeze(0).unsqueeze(1), sin[pos].unsqueeze(0).unsqueeze(1)).to(torch.bfloat16)

            o = F.scaled_dot_product_attention(
                q_rot, k_doc.expand(b, -1, -1, -1), v_doc.expand(b, -1, -1, -1), is_causal=False, enable_gqa=True
            )
            o = (o.float() * g_layer).transpose(1, 2).reshape(b, l, H * dh)
            delta = F.linear(o.to(attn.o_proj.weight.dtype), attn.o_proj.weight.detach())
            out = output[0] if isinstance(output, (tuple, list)) else output
            out = out + delta.to(out.dtype)
            return (out,) + tuple(output[1:]) if isinstance(output, (tuple, list)) else out

        handles.append(attn.register_forward_hook(hook, with_kwargs=True))
    return handles


def save_v2_ckpt(bank: DocFAv2Bank, path: Path, extra: Optional[dict] = None) -> None:
    payload = {"config": bank.config, "state_dict": bank.state_dict(), "extra": extra or {}}
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_v2_ckpt(path: Path, device: str = "cuda") -> DocFAv2Bank:
    payload = torch.load(path, map_location=device, weights_only=False)
    cfg = payload["config"]
    bank = DocFAv2Bank(**cfg).to(device)
    bank.load_state_dict(payload["state_dict"])
    bank.eval()
    return bank
