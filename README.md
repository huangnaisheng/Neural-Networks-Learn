# Neural Networks: Zero to Hero 知识库

> **来源课程**：Andrej Karpathy — *Neural Networks: Zero to Hero*（全 10 讲）  
> **学习周期**：2026-10-27 ~ 2026-11-29（附 2026-12-01 GPT-2 实测番外）  
> **定位**：个人与 AI Agent 共享的深度学习底层原理、手写实现与实验记录知识库。

---

## 快速入口

- **完整学习笔记**：[`笔记.md`](./笔记.md) — 按 Part 1–10 结构化整理，含核心概念、数学推导、踩坑记录与实测结论。
- **手写迷你 GPT（优化版）**：[`7/v3.py`](./7/v3.py) — 融合 FlashAttention、TF32/BF16、Nice Number 词表对齐与权重共享的字符级 GPT。
- **GPT-2 (124M) 复刻与推理**：[`10/train_gpt2.py`](./10/train_gpt2.py) / [`10/play_gpt2.py`](./10/play_gpt2.py)
- **GPT-2 幽灵词（Glitch Tokens）实测**：[`10/FunnyTest.txt`](./10/FunnyTest.txt)

---

## 目录与文件总览

| 目录 | 对应课程 | 核心内容 | 主要文件 |
| :--- | :--- | :--- | :--- |
| `1/` | Part 1: Micrograd | 标量自动求导引擎、计算图拓扑排序与手写 MLP | `Karpathy-microg.ipynb` |
| `2/` | Part 2: Makemore Part 1 | 二元字符统计（Bigram）与单层线性语言模型 | `Building Makemore.ipynb`, `names.txt` |
| `3/` | Part 3: Makemore Part 2 | 字符 Embedding 词向量与 Bengio 风格 MLP | `Building makemore MLP.ipynb`, `names.txt` |
| `4/` | Part 4: Makemore Part 3 | 激活值分布、梯度流、Kaiming 初始化与 BatchNorm | `makemore_mlp3.ipynb`, `神经网络最小骨架.txt`, `Activation Functions.png` |
| `5/` | Part 5: Makemore Part 4 | Becoming a Backprop Ninja：手推交叉熵与 BatchNorm 反向传播 | `Makingmore-BackpropNinjia.ipynb`, 手推笔记图 |
| `6/` | Part 6: Makemore Part 5 | WaveNet 风格分层扩张因果卷积网络 | `makemore：part5.ipynb`, `names.txt` |
| `7/` | Part 7: Let's build GPT | 从零手写 Decoder-only Transformer（Self-Attention / MHA / Residual / LayerNorm） | `Gpt-dev-cuda.ipynb`, `bigram.py`, `v2.py`, `v3.py`, 调试脚本 |
| `8/` | Part 8: State of GPT | 大模型四阶段训练（Pretraining → SFT → RM → RLHF）与上下文工程 | `Training pipeline.png`（文字笔记见 `笔记.md`） |
| `9/` | Part 9: GPT Tokenizer | 从零实现字节级 MiniBPE 分词器与 GPT-2 词表结构 | `MiniBpe.ipynb`, `encoder.json`, `vocab.bpe`, `tok400.model`, `tok400.vocab` |
| `10/` | Part 10: Reproduce GPT-2 (124M) | TF32/BF16、FlashAttention、`torch.compile`、梯度累积、DDP、HellaSwag 评测与官方权重推理 | `train_gpt2.py`, `train_gpt2_last.py`, `play_gpt2.py`, `play.ipynb`, `FunnyTest.txt` |

---

## 精选可运行参考脚本

| 脚本 | 用途 |
| :--- | :--- |
| [`7/trace_shape.py`](./7/trace_shape.py) | 最小尺寸（`B=1, T=4, C=8, n_head=2`）单步打印 Transformer 全流程张量形状 |
| [`7/mini_manual_mha.py`](./7/mini_manual_mha.py) | 极小数值手工演示 Multi-Head Attention 切头、点积、掩码与拼接 |
| [`7/visualize_attention.py`](./7/visualize_attention.py) | 训练轻量 GPT 并打印指定提示词的注意力权重矩阵 |
| [`7/v3.py`](./7/v3.py) | 基于 `7/v2.py` 升级的工业化字符级 GPT（FlashAttention + BF16 + 流式生成 + 自动存权重） |
| [`10/train_gpt2.py`](./10/train_gpt2.py) | GPT-2 (124M) 完整训练脚本（含 FineWeb-Edu 数据加载、DDP、HellaSwag 评测） |
| [`10/train_gpt2_last.py`](./10/train_gpt2_last.py) | 课堂手写跟练版 GPT-2 训练脚本（精简版，便于对照阅读） |
| [`10/play_gpt2.py`](./10/play_gpt2.py) | 使用手写 `GPT` 类加载 HuggingFace 官方 `gpt2` (124M) 权重做本地推理 |

---

## 给 Agent 的检索说明

1. **概念与踩坑优先查 [`笔记.md`](./笔记.md)**：几乎所有章节的关键推导、直觉解释和踩坑记录都在该文件内，按 Part 1–10 分节。
2. **代码结构对照**：看手写迷你 Transformer 细节优先读 [`7/v3.py`](./7/v3.py)；看完整 GPT-2 架构与工业加速技巧读 [`10/train_gpt2.py`](./10/train_gpt2.py)。
3. **导入注意**：`10/train_gpt2.py` 顶层包含训练与 DDP 初始化代码（无 `if __name__ == "__main__":` 保护），切勿直接 `import`；做推理复用请参考 [`10/play_gpt2.py`](./10/play_gpt2.py)。
4. **忽略文件**：本地权重（`*.pt`）、参考源码（`10/build-nanogpt/`）与旧版纯文本笔记（`笔记.txt`）已通过 `.gitignore` 排除，不在远端仓库中。
