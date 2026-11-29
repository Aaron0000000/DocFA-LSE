# DocFA-LSE: Pluggable Full-Attention Document Memory for AI Agents

**Solving the AI Agent Context Dilemma: Save 86% Context Without Losing Exact Precision**

> **解决 AI Agent 核心上下文痛点**：Agent 在多步任务、多文档核验与长程多轮对话中，把读过的文档全留上下文会引发**上下文爆炸、延迟飙升与注意力污染**，而做摘要压缩或稀疏 KV 淘汰（如 H2O）又会让精确数字/条款细节归零（0.0%~1.8%）。**DocFA-LSE** 将每篇文档离线独立编码为**可按需挂载/卸载（Plug & Unplug）的只读全量 KV 记忆槽**——Agent 不用时一键卸载（$g=0$，0 token / 0 显存 / 0 干扰），需要时 7.6 ms 挂载进原生全注意力精确读取，**省下 86.4% 活跃上下文与显存、端到端提速 8.28×，同时守住 96.3% ~ 100.0% 精确输出**。

[![Hugging Face Weights](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-DocFA--LSE%20Weights-yellow)](https://huggingface.co/junpuyang/DocFA-LSE-Qwen2.5-Coder-1.5B)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-green.svg)](https://www.python.org/)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1%2B-orange.svg)](https://pytorch.org/)
[![Tests](https://img.shields.io/badge/Unit%20Tests-48%20Passed-brightgreen.svg)](tests/)

---

## Why AI Agents Need DocFA-LSE / AI Agent 场景的三大真实痛点

When building real-world **AI Agents** (research agents, coding agents, financial/legal audit agents, multi-turn enterprise assistants), context management breaks down in three classic ways:

1. **Tool/Document Context Bloat & Context Rot（工具返回与多文档导致的上下文爆炸与污染）**
   An agent routinely reads 5–20 long files, reports, or retrieved chunks. Stuffing all of them into a monolithic prompt inflates active tokens and KV VRAM linearly ($O(N)$), slows responses down to seconds, and degrades accuracy via cross-document interference (**100.0% → 81.2%** at just 8 documents).
2. **Multi-Turn Agent Memory Tax vs. Lossy Compression（多轮 Agent 的“记忆税”与有损压缩困境）**
   A long document read on Turn 1 stays trapped in the KV cache for 20+ reasoning and tool-calling turns (**107,580** cumulative active tokens). Yet if the agent compresses history via summarization or historical-attention sparse KV eviction (e.g., H2O 20%), exact numbers and table cells are physically discarded before later turns ask for them — collapsing exact match to **0.0% ~ 1.8%**.
3. **Simultaneous Multi-Source Cross-Verification（Agent 多文档并发比对的后块偏置）**
   When an agent mounts 2–3 independently cached documents simultaneously to cross-check figures or clauses, naive independent-block stitching suffers severe recency bias (**56.7 pt** gap between `A-then-B` and `B-then-A`), while additive independent-softmax slots collapse into gibberish (**0.0%**).

**DocFA-LSE solves all three at the attention-memory layer** — treating every document as a **hot-pluggable, zero-sparsity, frozen KV memory cartridge** that an AI Agent can **mount on demand (`g=1`)**, **compare side-by-side**, and **unplug immediately after use (`g=0`)**.

---

## Key Results / 核心实测数据

All experiments run on a single 8GB GPU (`Qwen/Qwen2.5-Coder-1.5B`, bf16 + SDPA) under **100% unseen-entity** train/test splits.

### 1. Agent Multi-Document Knowledge Base: Context Savings vs. Precision (`exp13`, identical weights)

| Documents in Agent Memory $N$ | Full-Context Tokens | DocFA-LSE Tokens | **Context Saved** | Full-Context KV | DocFA-LSE KV | **E2E Speedup** | Full-Context EM | H2O-20% Sparse EM | **DocFA-LSE EM** |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2,061 | **2,061** | 0.0% | 56.4 MB | **56.4 MB** | **2.18×** | 1.000 | 0.000 | **1.000** |
| 2 | 3,918 | **2,057** | **47.5%** | 107.1 MB | **56.2 MB** | **3.32×** | 0.812 | 0.000 | **1.000** |
| 4 | 7,648 | **2,059** | **73.1%** | 209.1 MB | **56.3 MB** | **6.21×** | 0.812 | 0.000 | **1.000** |
| **8** | **15,094** | **2,058** | **86.4%** | **412.7 MB** | **56.3 MB** | **8.28×** | **0.812** | **0.000** | **1.000** |

### 2. Long-Horizon 20-Turn Agent Session: Freeze & Recall (`exp13`, ~4.9k-token doc)

| Metric (20-Turn Agent Session; Doc Used on Turn 1 & Turn 15, Unplugged on 18 Turns) | Traditional Full-Context | **DocFA-LSE (Plug & Unplug)** | Gain |
|---|---:|---:|---:|
| **Cumulative Active Context Tokens (20 turns)** | 107,580 | **19,671** | **-81.7% (5.47× less)** |
| **Average Active GPU KV VRAM** | 146.7 MB | **26.5 MB** | **-81.9% (5.54× less)** |
| **Turn-15 Mid-Document Recall (after 13 turns)** | 100.0% | **100.0%** | **Zero loss** |
| **Total 20-Turn Wall Time (incl. doc encode)** | 9.27 s | **8.69 s** | **1.07× faster** |

### 3. Single Long-Document Precision — 144 Unseen-Entity Tasks (`exp8`–`exp11`)

| Method | Pluggable KV (I1/I2/I3) | Overall EM | Answerable EM | Short (~490) | Medium (~2.1k) | **Long (~4.9k)** | Long Head/Mid/Tail | Decode Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `sparse_h2o_20_lora` (20% KV) | ❌ | 0.250 | 0.018 | 0.000 | 0.000 | 0.056 | 0.17 / 0.00 / 0.00 | 135.8 ms |
| `full_context` (Base) | ❌ | 0.458 | 0.565 | 0.750 | 0.611 | 0.333 | 0.42 / 0.08 / 0.50 | 314.6 ms |
| `DocFA-Add` (Additive Slot, 3.28M) | ✅ | 0.799 | 0.861 | 0.917 | 0.889 | 0.778 | 0.75 / 0.75 / 0.83 | 490.1 ms |
| `full_context_lora` (Joint, 3.27M) | ❌ | 0.889 | 0.917 | 0.833 | 0.972 | 0.944 | 0.83 / 1.00 / 1.00 | 242.9 ms |
| **`DocFA-LSE` (Ours)** | **✅** | **0.917** | **0.963** | **0.944** | **1.000** | **0.944** | **0.83 / 1.00 / 1.00** | **236.9 ms** |

### 4. Simultaneous Multi-Document Agent Verification (`exp12`, 60 unseen-company tasks, frozen document KV)

| Configuration (Independent Frozen KV + LSE) | Untrained Base | Joint Context | **DocFA-LSE + Toggle Query-Side LoRA (122.5s)** |
|---|---:|---:|---:|
| Single doc (`lse_A`) | 0.917 | 0.967 | **1.000 (60/60)** |
| 2 docs: A before B (`lse_AB`) | 0.200 | 0.933 | **1.000 (60/60)** |
| 2 docs: B before A (`lse_BA`) | 0.767 | — | **1.000 (60/60)** |
| **Order bias `\|lse_AB - lse_BA\|`** | **0.567** | — | **0.000 (eliminated)** |
| 3 docs simultaneous (`pos 0 / 1 / 2`) | — | — | **0.983 / 1.000 / 1.000 (avg 0.994)** |

---

## Architecture & Three Formal Invariants / 架构与三条不变量

```mermaid
flowchart LR
    subgraph S1["1. Offline Agent Memory Ingestion (I2: Write-Once Frozen KV)"]
        D["Docs / Files / Tool Outputs D1..DN"] --> E["Frozen Base LLM"] --> Pool["Immutable Read-Only KV Pool"]
    end
    subgraph S2["2. Agent Runtime Plug & Unplug (I1: Context Savings + I3: Zero Sparsity)"]
        Pool -->|"Unused Docs (g=0)"| Off["Unplugged: 0 Tokens / 0 VRAM / 0 Rot"]
        Pool -->|"Active Docs (g=1): 7.6ms R(offset)"| LSE["Exact LSE Full-Dense Attention (Native SDPA)"]
        P["Agent Dialogue / Scratchpad KV"] --> LSE
    end
    subgraph S3["3. High-Fidelity Agent Reasoning (Frozen Doc KV Preserved)"]
        Q["Agent Step / Query"] --> QL["Toggle Query-Side LoRA"] --> LSE --> Out["Exact Output / Honest Refusal"]
    end
```

| Invariant | Agent-Level Guarantee | Verification |
|---|---|---|
| **I1: Bitwise Zero-Impact Unplugging** | When $g_k = 0$, the document leaves zero tokens, zero VRAM, and zero context rot (`torch.equal` to absent). | `tests/test_invariants.py` |
| **I2: Immutable Standalone KV** | Each document is encoded once by the frozen base model and reused across any agent session or tool chain. | `tests/test_invariants.py` |
| **I3: Exact Full-Dense Readout** | Every token of a mounted document participates in exact softmax — never drops exact numbers or clauses. | `tests/test_invariants.py` |

---

## Quick Start / 快速开始

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Verify Core Package & Invariants (CPU, ~2s)

```bash
pytest
python -m docfa.cli invariants
python -m docfa.cli demo
```

### 3. Reproduce GPU Experiments (tested on 8GB VRAM with `Qwen/Qwen2.5-Coder-1.5B`)

```bash
export DOCFA_MODEL="Qwen/Qwen2.5-Coder-1.5B"
# PowerShell: $env:DOCFA_MODEL = "Qwen/Qwen2.5-Coder-1.5B"

# 1. Mathematical equivalence: Independent vs Concat vs LSE (CPU, <1s)
python experiments/exp1_softmax_semantics.py

# 2. Long-document precision vs H2O Sparse KV (144 unseen-entity tasks)
python experiments/exp8_longdoc_bench.py --arms no_doc,full_context,sparse_h2o_20,sparse_h2o_10 --out exp8_n4_baselines.json

# 3. Train matched 3.27M LoRA & evaluate Route C Pluggable LSE Fusion
python experiments/exp10_train_fullctx_lora.py --rank 12 --steps 400 --ckpt-out fullctx_lora_step400.pt
python experiments/exp11_route_c_lse.py --lora-ckpt fullctx_lora_step400.pt

# 4. Agent Context-Savings Benchmark (N=1..8 memory library + 20-turn agent session)
python experiments/exp13_context_savings.py --lora-ckpt fullctx_lora_step400.pt

# 5. Simultaneous multi-document comparison (Toggle Query-Side LoRA, ~2 min on 8GB GPU)
python experiments/exp12_train_route_c_multidoc.py --steps 800
```

---

## Repository Structure / 目录结构

```text
.
├── docfa/                          # Framework-agnostic reference implementation (I1/I2/I3)
├── tests/                          # 48 unit tests covering I1/I2/I3, RoPE, reader, policy, e2e
├── experiments/                    # Full reproducible experimental suite (exp1 ~ exp13)
│   ├── exp13_context_savings.py    # Agent multi-doc (N=1..8) & 20-turn context-savings benchmark
│   ├── exp12_train_route_c_multidoc.py  # Toggle Query-Side LoRA for 2/3-doc verification
│   ├── exp11_route_c_lse.py        # Route C: Independent KV + constant-offset RoPE + LSE fusion
│   ├── exp8_longdoc_bench.py       # LongDoc-144 evaluator + exact H2O sparse KV baseline
│   ├── PREDICTIONS_*.md / REPORT_*.md   # Pre-registered predictions & full milestone reports
│   └── results/*.json              # Complete raw JSON logs (all experiments preserved)
├── paper/
│   ├── DocFA_LSE_Paper.md          # Complete paper (Chinese + English Abstract)
│   ├── DocFA_LSE_Paper_Agent.docx  # Publication-formatted Word document
│   └── build_docx.py               # Zero-dependency OOXML Word builder
├── DocFA实验全记录汇总.md           # Full chronological research log (exp1 ~ exp13)
├── LICENSE                         # MIT License
├── pyproject.toml
└── requirements.txt
```

---

## Paper, Weights & Documentation / 论文、权重与文档

- **Pretrained LoRA Weights (Hugging Face)**: [`junpuyang/DocFA-LSE-Qwen2.5-Coder-1.5B`](https://huggingface.co/junpuyang/DocFA-LSE-Qwen2.5-Coder-1.5B) (`.pt` & `.safetensors`)
- **Full Paper (Markdown)**: [`paper/DocFA_LSE_Paper.md`](paper/DocFA_LSE_Paper.md)
- **Full Paper (Word `.docx`)**: [`paper/DocFA_LSE_Paper_Agent.docx`](paper/DocFA_LSE_Paper_Agent.docx)
- **Complete Research Archive**: [`DocFA实验全记录汇总.md`](DocFA实验全记录汇总.md)

## Related Work & License

Built upon and benchmarked against **FlashAttention** (Dao et al., NeurIPS 2022), **H2O** (Zhang et al., NeurIPS 2023), **Lost in the Middle** (Liu et al., TACL 2024), **Block-Attention** (Ma et al., ICLR 2025), **TurboRAG** (Lu et al., EMNLP 2025), **CacheBlend** (Yao et al., EuroSys 2025), **RoFormer** (Su et al., 2021), and **LoRA** (Hu et al., ICLR 2022). Released under the [MIT License](LICENSE).
