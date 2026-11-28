# N4-Fair 预测（写于运行之前）：同等 3.3M 参数与数据的公平终极裁判

- 时间：2026-11-28
- 目的：消除 N4 中“`slot_v2` 训练过 3.28M 参数 vs `full_context` 未训练”的不公平因素，用**同等规模 LoRA（3.27M 参数）+ 完全相同的 1,296 条训练样本与抽样序列 + 相同的优化器与步数**端到端微调 `full_context`，在同一批 144 题（100% 未见实体，短 ~490 / 中 ~2.1k / 长 ~4.9k tok）上正面硬刚，判定 DocFA-v2 到底有没有**纯架构优势**。
- 严格对齐项：
  - 参数量：`DocFA-v2` = **3,276,112**；`full_context_lora`（28 层 `q_proj, k_proj, v_proj, o_proj`，`r=12`，`scale=1.0`，`A~N(0,0.02)`, `B=0`）= **3,268,608**（误差 0.23%）。且 `full_context_lora` 允许同时适配 `K/V`（实际上给了上下文路径略大于 DocFA-v2 冻结 KV 的自由度）。
  - 数据与抽样：完全复用 `make_train_corpus(seed=101)` 的 54 篇训练 + 6 篇验证，完全相同的 36 条验证题（`seed=7`），完全相同的 2,000 步抽样顺序与 `use_shots` 抛硬币序列（`seed=0`），完全相同的目标序列（`gold + "\n"`，仅对答案 token 算交叉熵）。
  - 训练超参：`grad_accum=4`（500 优化步），`AdamW`（`lr=5e-4, weight_decay=0.01`），10% 线性 warmup + 余弦衰减至 10%，`grad_clip=1.0`，每 400 步验证并保留最优 checkpoint。
  - 8GB 显存无损工程：开启 `gradient_checkpointing` + 仅对答案位置切出 hidden states 过 `lm_head`（数学梯度 100% 等价，避免 5.5k×152k logits OOM）。
- 评测臂（同一批 144 题）：
  - `full_context_lora`（合并 LoRA 权重后跑完整全注意力缓存推理）
  - `sparse_h2o_20_lora`（对同一个训好的 LoRA 模型施加 20% H2O KV 稀疏剪枝，检验 LoRA 能否挽救稀疏注意力）
- 结果文件（均写新文件）：
  - `results/exp10_fullctx_lora_train.json`、`results/fullctx_lora_ckpt.pt`
  - `results/exp8_n4_fullctx_lora.json`

## 预测

| 编号 | 预测 | 置信度 |
|---|---|---|
| **PF.1** | `full_context_lora` 在短/中文档追平甚至略超 `slot_v2`：`short` 可答 EM 落在 **0.90 ~ 1.00**，`medium` 落在 **0.85 ~ 0.97**（对比 `slot_v2` 的 0.917 / 0.889） | 中高 |
| **PF.2** | `full_context_lora` 在 ~4.9k tok 长文档大幅拉升，与 `slot_v2`（0.778）进入缠斗：长文档可答 EM 落在 **0.70 ~ 0.92**，中段（`mid`）从未训练的 0.08 恢复至 **≥ 0.60** | 中 |
| **PF.3** | `full_context_lora` 无答案拒答率从未训练的 0.139 跃升至 **0.65 ~ 0.95**（追平或超过 `slot_v2` 的 0.611） | 中高 |
| **PF.4** | 训练开销：`full_context_lora` 每步需反传整篇长文档，总训练耗时为 `slot_v2`（508.6s）的 **1.3× ~ 2.8×**，且峰值显存更高 | 高 |
| **PF.5** | `sparse_h2o_20_lora` 依然崩塌（可答 EM **≤ 0.15**）：端到端 LoRA 救不了历史注意力稀疏剪枝造成的信息物理丢失 | 高 |
| **PF.6** | 合并 LoRA 后，`full_context_lora` 单题缓存解码延迟仍快于 `slot_v2`（约 **300 ~ 360 ms** vs `slot_v2` 490 ms） | 高 |

## 判决标准（运行前写死）

1. **若 `full_context_lora` 在 ~4.9k 长文档上领先 `slot_v2` ≥ +0.10（即 ≥ 0.88 vs 0.778）且 `mid` 明显占优**：说明单文档 5k 范围内 DocFA-v2 没有纯精度架构优势，其 N4 领先主要来自训练红利（以及冻结文档 KV 相对端到端 K/V LoRA 损失了约 10 pt）；DocFA 的价值需明确定位在“多文档按需激活 + 零干扰冻结 + 避免稀疏剪枝 + 可复用缓存”，若要追平单文档精度需开放编码侧 K/V 适配。
2. **若两者在 ~4.9k 长文档上差距在 ±0.05 内（`full_context_lora` ∈ [0.73, 0.83]）**：说明严格保持 I1/I2/I3（基座冻结 + 文档 KV 冻结复用 + 零稀疏）的 DocFA-v2 实现了**精度无损追平同等全注意力微调**，同时白拿独立缓存、零干扰冻结和低训练成本优势。
3. **若 `slot_v2` 在 ~4.9k 长文档或 `mid` 上仍领先 `full_context_lora` ≥ +0.08**：说明独立 softmax + Softmax-1 Null Key 在长文档中段抗稀释上具备**纯架构精度优势**。
