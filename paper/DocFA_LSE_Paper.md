# 面向 AI Agent 的可插拔全注意力文档记忆（DocFA-LSE）：节省 86% 上下文仍保持精确输出

**DocFA-LSE: Pluggable Full-Attention Document Memory for AI Agents — Saving 86% Context Without Losing Exact Precision**

---

## 摘要（Abstract）

在长程多步 **AI Agent**（如金融审计 Agent、研报分析 Agent、代码与合同核验 Agent）的真实运行过程中，上下文管理长期面临一个尖锐的工程与算法痛点：**“节省上下文”与“精确输出”难以兼得**。Agent 在执行复杂任务时往往需要跨多轮调用工具、读取多篇长文档并进行交叉核验：若将读过的全部文档与工具输出持续滞留于统一上下文，活跃 token、GPU KV 显存与推理延迟会随文档数和对话轮次线性膨胀，并引发严重的“上下文腐化（Context Rot）”与跨文档干扰；反之，若采用文本摘要或历史注意力稀疏 KV 淘汰（如 Heavy-Hitter / H2O）来压缩上下文，低历史注意力但高保真需求的数字与表格单元会在后续步骤提问前被物理删除，导致精确抽取准确率崩塌至 **0.0% ~ 1.8%**。

在 Block-Attention 与 TurboRAG 等离线块级 KV 复用范式的基础上，本文面向 AI Agent 的上下文管理痛点，构建了不依赖稀疏注意力的文档级可插拔全注意力记忆架构 **DocFA-LSE**。该架构以三条形式化不变量将“省上下文”与“保精确”彻底解耦：**I1 零影响拔除**（Agent 当前步骤无需的文档门控 $g=0$，0 活跃 token、0 GPU 显存、0 上下文腐化）、**I2 独立冻结编码**（每篇文档由冻结基座单次编码并永久封存，跨会话/跨工具链零重算复用）、**I3 全量稠密精确读出**（挂载文档 100% token 参与精确 softmax，杜绝稀疏丢字）。工程上，利用旋转位置编码（RoPE）的群组合性对独立缓存键施加常偏移 $R(\mathrm{offset})$，仅需 **7.61 ms** 即可实现与显式分块 Log-Sum-Exp（LSE）融合的数值等价，直接复用原生 Flash/SDPA 算子；针对 Agent **同时挂载多篇独立文档进行交叉核验**时的严重后块偏置问题，本文进一步提出**保持文档 KV 严格冻结的查询侧开关式 LoRA（Toggle Query-Side LoRA）**，无需重编任何离线记忆库即可彻底消除顺序偏置。

在 `Qwen2.5-Coder-1.5B`（单卡 8GB）与 100% 未见测试实体协议下，DocFA-LSE 在三大典型 Agent 痛点场景中取得决定性结果：
- **Agent 多文档库与多轮记忆省上下文（同一权重公平对照）**：在 8 篇中长文档库（~15.1k token）中，DocFA-LSE **节省 86.4% 活跃上下文与 GPU KV 显存**（2,058 vs. 15,094 token；56.3 vs. 412.7 MB），端到端提速 **8.28×**，同时精确准确率保持 **100.0%**（反超传统全上下文 **81.2%**，碾压 20% H2O 稀疏 **0.0%**）；在嵌入 ~4.9k 长文档的 20 轮长程 Agent 对话中，**累计节省 81.7% 上下文与 81.9% 平均 KV 显存**，隔 13 轮推理对话后第 15 轮重新挂载仍实现 **100.0%** 中段精准召回。
- **单篇长文档零稀疏高保真**：在 144 题多长度基准（最长 ~6.1k token，含双年份、表格/叙述与无答案拒答）上，可答准确率达 **96.3%**（中文档 **100.0%**，~4.9k 长文档 **94.4%** 且中段 **100.0%** 无 lost-in-the-middle），解码仅 **236.9 ms**，领先 20% H2O 稀疏 **+94.5 pt**、领先加性独立读出 **+16.6 pt** 且快 **2.07×**。
- **Agent 多文档同时挂载交叉核验零偏置**：仅需 **122.5 秒 / 3.59 GB 显存**的查询侧微调（文档 KV 全程冻结），双文档任意顺序同时插入均达 **100.0%**（顺序偏置由 56.7 pt 降至 **0.0 pt**），三文档同时插入平均达 **99.4%**（179/180）。

**关键词**：AI Agent 上下文管理；上下文节省；精确输出；独立 KV 编码；Log-Sum-Exp 融合；旋转位置编码；零稀疏全注意力

---

**Abstract.** Long-horizon **AI Agents** (e.g., financial audit, research, coding, and contract-verification agents) face an acute context-engineering bottleneck: **saving context and preserving exact precision rarely coexist**. During multi-step tool use and multi-turn planning, retaining all previously read documents in a monolithic prompt causes linear context inflation, KV memory bloat, latency spikes, and cross-document context rot. Conversely, shrinking history via summarization or historical-attention sparse KV eviction (e.g., H2O) physically discards low-salience numeric and tabular tokens before later agent steps query them, collapsing exact extraction to **0.0%–1.8%**. Building upon offline block-level KV reuse paradigms (Block-Attention and TurboRAG), we present **DocFA-LSE**, a pluggable full-attention document memory architecture tailored for AI Agent workflows. DocFA-LSE enforces three formal invariants: **(I1) bitwise zero-impact unplugging** ($g=0$ removes unused documents completely with 0 active tokens and 0 context rot), **(I2) write-once frozen standalone KV encoding**, and **(I3) exact full-dense readout** over all tokens of mounted documents. By applying a constant-offset RoPE shift $R(\mathrm{offset})$ to cached document keys (7.61 ms for ~4.9k tokens), DocFA-LSE achieves mathematical equivalence to exact chunked Log-Sum-Exp (LSE) attention fusion at native Flash/SDPA speed. To support unbiased simultaneous multi-document cross-verification without invalidating frozen agent memory caches, we further introduce **Toggle Query-Side LoRA**, which adapts only query decoding while keeping document encoders strictly frozen. On `Qwen2.5-Coder-1.5B` (8GB GPU) under strict entity-disjoint evaluation: (1) under identical weights across an 8-document (~15.1k-token) agent memory library, DocFA-LSE **saves 86.4% active context tokens and GPU KV memory** with an **8.28×** end-to-end speedup while sustaining **100.0%** exact match (vs. **81.2%** for full context and **0.0%** for 20% H2O); across 20-turn agent sessions containing a ~4.9k-token report, it **saves 81.7% cumulative context tokens and 81.9% average KV VRAM** with **100.0%** Turn-15 mid-document recall; (2) on 144 multi-length tasks (up to ~6.1k tokens), it reaches **96.3%** answerable exact match (**100.0%** medium, **94.4%** ~4.9k long with **100.0%** mid accuracy) at **236.9 ms/query**; (3) with 122.5s of query-only training (3.59 GB VRAM), simultaneous multi-document verification achieves **100.0%** on both two-document orderings (0.0 pt order bias) and **99.4%** across three-document plug-ins.

---

## 1. 引言：AI Agent 上下文管理的核心痛点

随着大语言模型从单轮对话演进为能够自主规划、调用工具与处理外部文档的 **AI Agent**（如财务审计 Agent、研报分析 Agent、代码库助手与法务核验 Agent），**上下文窗口已成为最稀缺的系统资源与最主要的精度瓶颈**。在真实 Agent 工作流中，开发者持续遭遇三大结构性痛点（表 1）：

1. **痛点一：多文档/工具返回导致的上下文爆炸与腐化（Context Bloat & Rot）**：一个研究或审计 Agent 在单次任务中常需连续读取 5~20 篇长报告或工具返回文本。若沿用传统全上下文拼接（Full-Context），活跃 token 与 GPU KV 显存随文档数 $N$ 线性暴涨（8 篇文档即达 15,094 token / 412.7 MB），端到端延迟飙升至 3.54 秒，且大量无关文档抢占 softmax 分母，导致 Agent 的精确抽取率直接从 100% 跌至 **81.2%**。
2. **痛点二：多轮 Agent 的“记忆税”与有损压缩悖论**：Agent 第 1 轮读完一篇 ~4.9k 长文档后，第 2~14 轮往往在做子任务规划、调用其他工具或回答追问；传统上下文无法卸载第 1 轮文档，迫使 4.9k token 白白常驻 20 轮（累计扫描 107,580 token）。但若为了省上下文而引入历史注意力稀疏 KV 淘汰（如 H2O 20%），数字与表格明细在被后续步骤提问前即被物理剪枝，准确率骤降至 **0.0% ~ 1.8%**。
3. **痛点三：多源交叉核验时的并发崩塌与顺序偏置**：当 Agent 需要同时调出 2~3 份独立文档比对关键指标时，加性独立读出（Additive Cross-Attention）不仅单文档精度低 16.6 pt、解码慢 2 倍，双文档并发更是直接输出乱码（**0.0%**）；即便采用 LSE 拼接，未适配的模型也会出现高达 **56.7 pt** 的后块偏置（无脑抄排在后面的文档）。

**表 1：四种长/多文档架构在“上下文节省”与“精确输出”核心维度上的实测对比总览**

| 架构范式 | 活跃上下文节省（8 文档 / 20 轮对话） | ~4.9k 长文档精确 EM | 8 文档库精确 EM | 多文档并发比对 | 单题解码耗时 |
|---|---|---|---|---|---|
| 传统全上下文（Full-Context LoRA） | 0% / 0%（随 $N, T$ 线性膨胀） | 94.4% | 81.2%（跨文档干扰） | 93.3%（需联合重算） | 242.9 ms |
| 历史注意力稀疏 KV（H2O 20%） | 仅解码省 80% KV（预填充仍全量） | **5.6%**（总 1.8%） | **0.0%**（彻底失效） | 不可用 | 135.8 ms |
| 加性独立读出（DocFA-Add） | ✅ 按需插拔 | 77.8% | — | **0.0%**（叠加乱码） | 490.1 ms |
| **DocFA-LSE（本文架构）** | **✅ 省 86.4% / 省 81.7%** | **94.4%**（总可答 **96.3%**） | **100.0%**（**8.28×** 提速） | **100.0%** / **99.4%**（3 篇） | **236.9 ms** |

> **核心洞见**：节省上下文的正确方式，不是在**文档内部**做“有损稀疏删字”，而是把**文档整体**做成“可按需插拔的独立精确记忆”——**无关文档 100% 拔除（省下 80%+ 上下文），相关文档 100% 保留全部 token 做精确全注意力（守住 96%~100% 精确输出）**。

围绕这一核心思想，本文的主要贡献聚焦为三点：

1. **以“省上下文 × 零稀疏保精确”为目标的 DocFA-LSE 架构与系统验证**：在 Block-Attention / TurboRAG 离线块级 KV 复用基础上，确立并验证 I1（零影响拔除）、I2（冻结独立编码）、I3（全量稠密读出）三条不变量，在同一模型权重下实证了多文档库 **86.4%** 与 20 轮长对话 **81.7%** 的上下文节省，并实现最高 **8.28×** 端到端提速与精度反超。
2. **精确 LSE 融合 vs. 稀疏 KV vs. 加性独立读出的系统消融**：从数学与 144 题未见实体基准定量证明，常偏移 RoPE（7.61 ms）+ 精确 LSE 融合不仅彻底战胜 H2O 稀疏（96.3% vs. 1.8%）与加性独立读出（94.4% vs. 77.8%，快 2.07×），更通过消除短文档前缀污染在总体可答率上反超联合全上下文（96.3% vs. 91.7%）。
3. **冻结文档 KV 的查询侧开关式 LoRA（Toggle Query-Side LoRA）**：揭示并定量定位了多篇独立文档同时 LSE 插入时的严重后块偏置（56.7 pt），提出仅在查询解码侧启用轻量 LoRA 的适配机制，在 **100% 锁死离线文档缓存不重编**的前提下，仅用 122.5 秒训练即将双文档任意排序做到 **100.0%**、三文档同时插入做到 **99.4%**。

---

## 2. 核心方法：DocFA-LSE 如何同时实现“省上下文”与“保精确”

### 2.1 三条系统不变量：解耦“省”与“准”的根源

传统模型把“文档”与“当前对话”绑死在同一个 KV 缓存里，导致想省上下文就只能删文档里的字。DocFA-LSE 将上下文拆解为**独立前缀 $P$**、**若干离线文档槽 $\{D_1, \dots, D_M\}$** 与**当前查询流 $Q$**，通过三条可测不变量把“省上下文”和“保精确”彻底解耦：

- **I1 零影响拔除（省上下文的根源）**：当文档 $D_k$ 门控 $g_k = 0$ 时，该文档完全不进入 GPU 活跃上下文（0 token、0 KV 显存、0 注意力计算），主路径输出与“文档从未存在”逐位等价。多文档库中未命中的 $N-1$ 篇、多轮对话中不需要文档的轮次均处于 $g=0$ 状态，活跃上下文保持 $O(1)$ 恒定。
- **I2 独立冻结编码（省重复算力与防前缀污染的根源）**：每篇文档 $D_k$ 在完全脱离前缀与其他文档的条件下，由冻结基座模型单独前向编码一次（内部位置 $0 \dots L_k-1$），封存逐层全量 `bf16` KV 只读缓存。任何会话、任何组合直接复用，彻底免除重复预填充，并杜绝前序文本污染文档表示。
- **I3 全量稠密读出（保精确输出的根源）**：一旦文档 $D_k$ 被唤醒（$g_k = 1$），其全部 $L_k$ 个 token 完整参与精确 softmax 计算，严禁任何基于历史注意力的稀疏剪枝或 token 淘汰。

```mermaid
flowchart LR
    subgraph S1["离线一次编码（I2 冻结基座）"]
        D1["文档 D1..DN"] --> E["Frozen Prefill"] --> Pool["只读全量 KV 池（CPU/盘）"]
    end
    subgraph S2["按需插拔编排（I1 省上下文 + I3 零稀疏）"]
        Pool -->|"无关文档 g=0"| Drop["彻底拔除：0 Token / 0 VRAM"]
        Pool -->|"选中文档 g=1: 7.6ms RoPE 偏移"| LSE["精确 LSE 全量融合（原生 SDPA）"]
        P["对话/前缀 KV"] --> LSE
    end
    subgraph S3["查询解码（冻结文档 KV 不变）"]
        Q["当前问题"] --> QL["查询侧开关式 LoRA"] --> LSE --> Ans["精确输出 / 诚实拒答"]
    end
```

### 2.2 常偏移 RoPE 重锚定与精确 LSE 融合

由于文档 $D_k$ 离线编码时其缓存键位于内部位置 $j \in \{0, \dots, L_k-1\}$，即 $K_{D_k}^{\text{cached}}[j] = R(j)K_{D_k}^{\text{raw}}[j]$，当推理时需要将选中的 $m$ 篇文档（$g_k=1$）按顺序插入逻辑偏移 $\mathrm{offset}_k$ 处，并与前缀 $P$、查询 $Q$ 做**带门控的精确 LSE 融合**：

$$O_{\text{LSE}} = \frac{\sum_{s} g_s e^{\mathrm{LSE}_s - M} O_s}{\sum_{s} g_s e^{\mathrm{LSE}_s - M}}, \qquad M = \max_{s:\, g_s > 0} \mathrm{LSE}_s$$

利用旋转矩阵的群组合恒等式 $R(\mathrm{offset}_k + j) = R(\mathrm{offset}_k)R(j)$，逻辑位置 $p$ 的查询与文档键的内积满足：

$$\big\langle R(p)\, q,\; R(\mathrm{offset}_k + j)\, K_{D_k}^{\text{raw}}[j] \big\rangle = \big\langle R(p - \mathrm{offset}_k)\, q,\; K_{D_k}^{\text{cached}}[j] \big\rangle = \big\langle R(p)\, q,\; R(\mathrm{offset}_k)\, K_{D_k}^{\text{cached}}[j] \big\rangle$$

这一性质带来两大关键优势：
1. **毫秒级插拔 + 原生全速解码**：对选中的 $K_{D_k}^{\text{cached}}$ 施加一次常偏移逐元素旋转 $R(\mathrm{offset}_k)$（~4.9k token 仅耗时 **7.61 ms**），即可直接拼入标准 `DynamicCache` 复用原生 Flash/SDPA 内核，单题解码仅 **236.9 ms**（比 28 层外挂 hook 的加性读出快 **2.07×**）。
2. **维持合法概率单纯形**：与加性独立读出（$O_{\text{main}} + \sum_s g_s O_s$）无视分母配分函数 $Z_s = e^{\mathrm{LSE}_s}$、导致多文档叠加模长膨胀 2× 并输出乱码不同，精确 LSE 融合在任意单篇/多篇组合下严格保持归一化注意力分布，未训练基座单篇即可直接达到 **91.7%**。

### 2.3 冻结文档 KV 的查询侧开关式 LoRA（解决多文档同时插入偏置）

当业务需要**同时插入 2~3 篇独立编码的同结构文档**让模型自主比对时，因为文档 B 离线编码时未见过文档 A，未训练基座会产生高达 **56.7 pt 的后块偏置**（偏心靠近问题的末尾块：`A前B后` 仅 20.0%，换序 `B前A后` 升至 76.7%）。

为了在不破坏 **I2（文档 KV 永久冻结复用）** 的前提下彻底根治该问题，本文采用**开关式查询侧 LoRA（Toggle Query-Side LoRA）**：
- **离线编码文档时**：关闭 LoRA（`lora_enabled = False`），全部文档严格用冻结基座单次编码并封存；
- **查询训练与解码时**：仅在注意力层 `q_proj / k_proj / v_proj / o_proj` 开启秩 $r=12$（3.27M 参数，仅占基座 0.21%）的轻量 LoRA；训练中随机抽取 $K \in \{1, 2, 3\}$ 篇冻结文档并随机打乱目标块位置与查询年份，**仅对查询与答案段反传梯度**。

该设计既保证离线文档库永不因模型微调而失效，又把多文档训练成本压至极限：**800 步仅需 122.5 秒、峰值显存仅 3.59 GB**。

---

## 3. 实验结果：用硬数据证明“既大幅省上下文，又保住精确输出”

全部实验在单卡 **RTX 5060 Laptop 8GB** 与 **`Qwen2.5-Coder-1.5B`**（bf16 + sdpa，贪心解码）上完成。为彻底杜绝训练泄漏与捷径作弊，所有基准均严格执行**训练/测试公司与业务单元 100% 互斥**、**当年（右列）与上一年（左列）50/50 均衡提问**、**头/中/尾位置均衡覆盖**。

### 3.1 核心验证一：大幅节省上下文的同时，反超传统全上下文的精度与速度

为彻底剥离训练因素，我们在**完全相同的模型权重**（已合并 3.27M `fullctx_lora_step400.pt`）下，在两个最典型的真实“省上下文”场景中将 DocFA-LSE 与传统全上下文及 H2O 稀疏压缩正面硬刚。

#### 场景 A：多文档知识库扩展（$N \in \{1, 2, 4, 8\}$ 篇未见中长报告，文档库总长 2.1k → 15.1k token）

**表 2：多文档库扩展场景下的上下文节省、GPU KV 显存、端到端耗时与精确准确率对比（同一模型权重，每档 16 题）**

| 文档数 $N$ | 传统上下文 Token | DocFA-LSE Token | **上下文节省** | 传统 KV 显存 | DocFA-LSE KV | 传统端到端耗时 | DocFA-LSE 耗时 | **端到端加速** | 传统 EM | H2O-20% EM | **DocFA-LSE EM** |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 2,061 | **2,061** | 0.0% | 56.4 MB | **56.4 MB** | 606.9 ms | **278.6 ms** | **2.18×** | 1.000 | 0.000 | **1.000** |
| 2 | 3,918 | **2,057** | **47.5%** | 107.1 MB | **56.2 MB** | 884.0 ms | **266.6 ms** | **3.32×** | 0.812 | 0.000 | **1.000** |
| 4 | 7,648 | **2,059** | **73.1%** | 209.1 MB | **56.3 MB** | 1,670.4 ms | **268.8 ms** | **6.21×** | 0.812 | 0.000 | **1.000** |
| **8** | **15,094** | **2,058** | **86.4%** | **412.7 MB** | **56.3 MB** | **3,543.1 ms** | **428.0 ms** | **8.28×** | **0.812** | **0.000** | **1.000** |

> **关键结论 A**：当文档库扩至 $N=8$（15.1k token）时，传统全上下文膨胀至 **412.7 MB / 3.54 秒** 且准确率因跨文档干扰跌至 **81.2%**，H2O 20% 稀疏压缩全程 **0.0%**；而 DocFA-LSE 将活跃上下文锁定在 $O(1)$ 恒定水平，**节省 86.4% 上下文与 KV 显存、提速 8.28×**，同时保持 **100.0%（16/16）满分精确输出**（反超传统全上下文 **+18.8 pt**）。

#### 场景 B：20 轮多轮长对话冻结与召回（嵌入 ~4.9k 长文档，6 组独立会话）

用户在第 1 轮引入一篇 ~4.9k token 长报告，在第 1 轮（文档头段）与第 15 轮（隔 13 轮无关业务对话后查询文档中段）进行精确数字提问，其余 18 轮正常聊天。传统全上下文必须让 4.9k 文档常驻 20 轮；DocFA-LSE 仅在第 1、15 轮插回该文档 KV，其余 18 轮 $g=0$ 拔除（表 3）。

**表 3：20 轮多轮对话（含 ~4.9k 长文档）累计上下文节省、显存、耗时与精确召回率对比（6 组会话均值）**

| 评测指标（20 轮会话，第 1 / 15 轮查询长文档） | 传统 Full-Context（文档常驻 20 轮） | **DocFA-LSE（按需插拔 + 18 轮 $g=0$ 冻结）** | 核心收益 |
|---|---|---|---|
| **20 轮累计活跃上下文 Token** | 107,580 | **19,671** | **节省 81.7%（5.47×）** |
| **平均单轮活跃上下文 Token** | 5,379 | **984** | **节省 81.7%** |
| **平均活跃 GPU KV 显存** | 146.7 MB | **26.5 MB** | **节省 81.9%（5.54×）** |
| 第 1 轮精确召回 EM（头段） | 0.667 (4/6) | **0.667 (4/6)** | 零损失持平 |
| **第 15 轮精确召回 EM（隔 13 轮查中段）** | 1.000 (6/6) | **1.000 (6/6)** | **100% 零损失召回** |
| 非文档轮单轮耗时（18 轮均值） | 429.1 ms | **389.9 ms** | 快 **1.10×** |
| 20 轮总耗时（DocFA-LSE 已计入首次编码） | 9.27 s | **8.69 s** | 快 **1.07×** |

> **关键结论 B**：在 20 轮多轮长对话中，DocFA-LSE **累计节省 81.7% 上下文与 81.9% 平均 GPU KV 显存**，隔 13 轮对话后重新插回仍实现 **100.0%（6/6）** 中段精确召回，且总耗时比传统常驻缓存更短。

---

### 3.2 核心验证二：单篇长文档精度——全面碾压稀疏 KV 与加性读出（LongDoc-144）

在包含 **短（490 tok）/ 中（2,103 tok）/ 长（4,884 tok，最高 6,063 tok）** 三档长度、表格与自然语言叙述双结构、当年/上一年双列及 36 道无答案拒答题的 **144 题未见实体基准** 上（表 4），DocFA-LSE 在**零额外重训**下直接取得全场最高综合与可答准确率：

**表 4：LongDoc-144 长文档基准主结果对比（100% 未见实体，108 可答 + 36 无答案）**

| 方法 | 独立可插拔 (I1/I2/I3) | 综合 EM | 可答 EM | 当年 / 上一年 | 无答案拒答 | 短 (~490) | 中 (~2.1k) | **长 (~4.9k)** | 长文档 头/中/尾 | 表格 / 叙述 | 单题解码耗时 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `no_doc`（无文档下界） | — | 0.250 | 0.000 | 0.00 / 0.00 | 1.000 | 0.000 | 0.000 | 0.000 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 | 326.2 ms |
| `sparse_h2o_20`（未训稀疏） | ❌ 稀疏 | 0.146 | 0.028 | 0.00 / 0.06 | 0.500 | 0.056 | 0.000 | 0.028 | 0.08 / 0.00 / 0.00 | 0.01 / 0.06 | 221.7 ms |
| `sparse_h2o_20_lora`（微调稀疏） | ❌ 稀疏 | 0.250 | **0.018** | 0.02 / 0.02 | 0.944 | 0.000 | 0.000 | **0.056** | 0.17 / 0.00 / 0.00 | 0.03 / 0.00 | 135.8 ms |
| `full_context`（未训全注意力） | ❌ 需重算 | 0.458 | 0.565 | 0.59 / 0.54 | 0.139 | 0.750 | 0.611 | 0.333 | 0.42 / **0.08** / 0.50 | 0.58 / 0.53 | 314.6 ms |
| `DocFA-Add`（加性独立读出） | ✅ 相加 | 0.799 | 0.861 | 0.82 / 0.91 | 0.611 | 0.917 | 0.889 | 0.778 | 0.75 / 0.75 / 0.83 | 0.85 / 0.89 | 490.1 ms |
| `full_context_lora`（联合全注意） | ❌ 需重算 | 0.889 | 0.917 | 0.96 / 0.87 | **0.806** | 0.833 | 0.972 | **0.944** | 0.83 / **1.00 / 1.00** | 0.90 / 0.94 | 242.9 ms |
| **`DocFA-LSE`（本文）** | **✅ 可插拔** | **0.917** | **0.963** | **0.96 / 0.96** | 0.778 | **0.944** | **1.000** | **0.944** | **0.83 / 1.00 / 1.00** | **0.97 / 0.94** | **236.9 ms** |

> **关键结论 C**：
> 1. **彻底淘汰历史注意力稀疏 KV**：即便是 LoRA 微调后的模型，开启 20% H2O 稀疏仍跌至 **1.8%**；DocFA-LSE 保持零稀疏全量读出，领先 **+94.5 个百分点**。
> 2. **全面碾压加性独立读出**：DocFA-LSE 在 ~4.9k 长文档领先 `DocFA-Add` **+16.6 pt**（94.4% vs. 77.8%），且解码快 **2.07×**（236.9 vs. 490.1 ms）。
> 3. **独立编码反超联合全上下文**：DocFA-LSE 在 ~2.1k 中文档拿 **100.0%（36/36）**、~4.9k 长文档拿 **94.4%（中段/尾段均 100%）**、全基准 108 道可答题仅错 4 题（**96.3%**），且在短文档上通过隔绝前序 `SHOTS_3` 表格的前缀污染以 **94.4% vs. 83.3%** 反超联合全上下文。

---

### 3.3 核心验证三：多篇独立文档同时插入比对与去偏置（MultiDoc-60 & 3-Doc-180）

当用户需要**同时插入 2~3 篇独立编码的同结构文档**让模型自主识别来源并比对时，表 5 展示了在 100% 未见测试公司上的对比结果：

**表 5：多篇独立编码文档同时 LSE 插入的跨来源比对准确率（60 题未见公司，文档 KV 100% 冻结不重编）**

| 测试形态（全部为冻结独立 KV + LSE 融合） | 联合上下文参考（未训） | DocFA-LSE 未训练基座 | **DocFA-LSE + 查询侧 LoRA（122.5s）** |
|---|---|---|---|
| 单篇目标文档 (`lse_A`) | 0.967 | 0.917 | **1.000 (60/60)** |
| 双篇同插：A 前 B 后 (`lse_AB`) | 0.933 | 0.200（63.3% 抄 B） | **1.000 (60/60)** |
| 双篇同插：B 前 A 后 (`lse_BA`) | — | 0.767（15.0% 抄 B） | **1.000 (60/60)** |
| **双篇顺序偏置 `\|lse_AB - lse_BA\|`** | — | **0.567** | **0.000（彻底归零）** |
| 三篇同插：目标在第 1 / 中 / 第 3 块 | — | — | **0.983 / 1.000 / 1.000（均 0.994）** |

> **关键结论 D**：保持全部离线文档 KV 100% 冻结不动，仅花 **122.5 秒（峰值显存 3.59 GB）** 在查询侧微调 3.27M LoRA，即可将双文档任意顺序同时插入全部推至 **100.0%**（超越联合上下文 93.3%）、彻底消除 56.7 pt 后块偏置，并在三篇独立文档同时插入时取得 **99.4%（179/180）** 的位置无关高精度。

---

### 3.4 数学等价性与工程不变量核验

- **LSE 融合精确性**：小矩阵数值校验显示，门控全开时 LSE 合并与拼接 softmax 相对误差仅 **`0.0 ~ 9.0e-8`**，关断门控（$g_A=0$）时精确为 **0.000**（传统拼接仍泄漏 23.8%）。在 `Qwen2.5-Coder-1.5B` 第 0 层上，常偏移 RoPE 缓存拼接与显式分块 LSE 合并相对误差仅 **`0.0082`**（bf16 精度内等价），~4.9k 文档偏移耗时仅 **7.61 ms**。
- **不变量与显存核算**：`docfa/` 参考库 **48/48 单元测试**与三条不变量（I1/I2/I3）全部通过。`Qwen2.5-Coder-1.5B`（GQA 2 KV 头，bf16）下单篇 200-token 文档 KV 仅占 **5.47 MB**，~4.9k 长文档仅占 **137 MB**（单次离线编码 152.4 ms），单张 8GB 消费级显卡即可流畅支撑多文档独立槽库与毫秒级插拔。

---

## 4. 相关工作与本文差异化定位（Related Work）

**长上下文退化与稀疏 KV 压缩。** Liu et al. [2024] 揭示了大语言模型在长上下文中普遍存在 *Lost in the Middle* 现象。为压缩显存，H2O [Zhang et al., 2023] 等稀疏方法基于历史累积注意力分数淘汰 token，但在精确数字与表格明细任务上存在根本因果错配（本文实测 20% 预算下准确率跌至 0.0% ~ 1.8%）。

**离线块级 KV 复用与精确 LSE 融合。** FlashAttention [Dao et al., 2022] 确立了分块精确 LSE 合并的数学基础；面向 RAG 场景，Block-Attention [Ma et al., 2025] 与 TurboRAG [Lu et al., 2025] 提出独立预计算文档块 KV 并借助 RoPE [Su et al., 2021] 重置位置以加速预填充，CacheBlend [Yao et al., 2025] 则通过选择性重算少量高偏差 token 弥补跨块交互损失。**本文与上述工作同属离线 KV 复用范式，但形成了三项清晰差异化贡献**：（1）聚焦**“节省 80%+ 上下文同时不丢精确数字”**，在同一模型权重下给出多文档库与 20 轮多轮对话的上下文/显存/延迟/精度四维硬数据；（2）定量对比 H2O 稀疏、加性独立读出与精确 LSE 融合，证伪稀疏与加性两条替代路线；（3）区别于原方案微调整个模型（导致离线文档 KV 失效），本文提出**冻结文档 KV 的查询侧开关式 LoRA [Hu et al., 2021]**，以 2 分钟代价彻底根治多独立块后块偏置并完整保留 I2 离线缓存复用性。

---

## 5. 局限性与未来工作（Limitations）

1. **更大参数规模与真实异构语料**：本文全部受控实验在 `Qwen2.5-Coder-1.5B` [Hui et al., 2024] 与严格实体互斥的合成多节财务报告上完成；后续将在 7B~32B 指令模型与真实财报 PDF、法律合同及多跳推理基准上验证扩展性。
2. **超大规模并发与融合算子**：当前验证了最多 8 文档库按需插拔与 3 文档同时比对；面向 20~100 篇文档库，结合语义粗排路由器（I1 拔除）与静态融合的查询侧 LoRA 推理内核，可将多文档并发延迟进一步锁定在 ~240 ms 原生水平。

---

## 6. 结论（Conclusion）

本文面向 **AI Agent 长程多步任务中的上下文管理痛点**，围绕**“如何在大幅节省上下文的同时保持精确输出”**这一核心难题，系统构建并验证了可插拔全注意力文档记忆架构 **DocFA-LSE**。全部实验一致表明：

1. **解决 Agent 上下文爆炸不能靠文档内稀疏删字，而应靠文档级按需插拔**：H2O 20% 稀疏 KV 将精确输出摧毁至 0.0%~1.8%，而 DocFA-LSE 通过 I1 拔除与 I3 全量读出，在 8 文档 Agent 记忆库上**节省 86.4% 活跃上下文与 KV 显存、提速 8.28×** 且保持 **100.0%** 精确输出（反超传统全上下文 81.2%），在 20 轮长程 Agent 对话中**累计节省 81.7% 上下文与 81.9% KV 显存**并保持第 15 轮 **100.0%** 精准召回。
2. **精确 LSE 融合是独立文档 KV 的无损挂载方式**：以 7.61 ms 常偏移 RoPE 接入原生 SDPA，在 ~4.9k 长文档上拿到 **96.3%** 可答准确率（中文档 100%、长文档 94.4% 无中段退化）与 **236.9 ms** 原生速度，全面超越加性独立读出并小幅反超联合全上下文。
3. **冻结文档 KV + 查询侧开关式 LoRA 兼得缓存复用与多源交叉核验精度**：仅需 122.5 秒、3.59 GB 显存微调，即可在不重编任何离线 Agent 文档记忆的前提下，将双文档任意顺序同时挂载做到 **100.0%**（顺序偏置归零）、三文档同时挂载做到 **99.4%**。

---

## 参考文献（References）

1. Dao, T., Fu, D. Y., Ermon, S., Rudra, A., & Ré, C. (2022). *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*. Advances in Neural Information Processing Systems (NeurIPS 2022).
2. Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2021). *LoRA: Low-Rank Adaptation of Large Language Models*. arXiv:2106.09685 (ICLR 2022).
3. Hui, B., Yang, J., Cui, Z., et al. (2024). *Qwen2.5-Coder Technical Report*. Qwen Team, Alibaba Group.
4. Liu, N. F., Lin, K., Hewitt, J., Paranjape, A., Bevilacqua, M., Petroni, F., & Liang, P. (2024). *Lost in the Middle: How Language Models Use Long Contexts*. Transactions of the Association for Computational Linguistics (TACL 2024).
5. Lu, S., Wang, H., Rong, Y., Chen, Z., & Tang, Y. (2025). *TurboRAG: Accelerating Retrieval-Augmented Generation with Precomputed KV Caches for Chunked Text*. EMNLP 2025 (arXiv:2410.07590).
6. Ma, D., Wang, Y., & Lan, T. (2025). *Block-Attention for Efficient Prefilling*. International Conference on Learning Representations (ICLR 2025, arXiv:2409.15355).
7. Su, J., Lu, Y., Pan, S., Murtadha, A., Wen, B., & Liu, Y. (2021). *RoFormer: Enhanced Transformer with Rotary Position Embedding*. arXiv:2104.09864.
8. Yao, J., et al. (2025). *CacheBlend: Fast Large Language Model Serving for RAG with Cached Knowledge Fusion*. ACM EuroSys 2025 (Best Paper Award, arXiv:2405.16444).
9. Zhang, Z., Sheng, Y., Zhou, T., Chen, T., Zheng, L., Cai, R., Song, Z., Tian, Y., Ré, C., Barrett, C., Wang, Z., & Chen, B. (2023). *H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models*. Advances in Neural Information Processing Systems (NeurIPS 2023).
