# Tiny-LLM-From-Scratch

基于 PyTorch 从零实现的轻量级 LLM（Large Language Model）训练与推理项目，实现了类 LLaMA2 的 Decoder-only Transformer，并完成了从预训练到 SFT（监督微调）的完整流程实践。

---

# 项目简介

本项目主要用于学习与实践 LLM 的完整训练 Pipeline，包括：

* Tokenizer 训练
* Pretrain Dataset 构建
* SFT 数据处理
* Transformer 模型实现
* 模型训练与推理
* 文本生成
* 模型导出


---

# 已实现功能

## Transformer 核心模块

* RMSNorm
* Rotary Position Embedding（RoPE）
* Grouped Query Attention（GQA）
* Causal Self-Attention
* SwiGLU MLP
* Weight Tying
* KV Cache
* Top-k Sampling
* Temperature Sampling

---

# 项目结构

```text
LLaMA2/
│
├── tokenizer_k/              # tokenizer 文件
├── data/
│   ├── pre_data/             # 预训练数据
│   └── sft_data/             # SFT 数据
│
├── data_process/             # 处理后的 jsonl 数据
│
├── base_model_215M/          # 预训练模型
├── sft_model_215M/           # SFT 模型
│
├── k_model.py                # Transformer 模型实现
├── dataset.py                # Dataset 实现
├── ddp_pretrain.py           # 多卡预训练
├── ddp_sft_full.py           # 指令微调
├── sample.py                 # 推理生成
├── export_model.py           # 导出 HuggingFace 格式
└── deal_dataset.py           # 数据处理
```

---

# 环境配置

```bash
pip install torch transformers tqdm sentencepiece
```

推荐环境：

* Python 3.10+
* PyTorch 2.x
* CUDA 12.x

---

# 数据集下载

## 预训练数据集

使用 SeqMonkey Open Corpus：

```bash
bash download_dataset.sh
```

或手动下载：

* SeqMonkey Open Corpus
* BelleGroup SFT Dataset

---

# 数据处理

将原始数据转换为训练所需 jsonl 格式：

```bash
python deal_dataset.py
```

处理后会生成：

```text
seq_monkey_datawhale.jsonl
BelleGroup_sft.jsonl
```

---

# 模型训练

## 预训练


多卡训练：

```bash
python ddp_pretrain.py
```

---

## SFT 指令微调

在预训练模型基础上继续训练：

```bash
python ddp_sft_full.py
```

---

# 推理测试

生成文本：

```bash
python sample.py
```

示例输出：

```text
北京大学是中国著名的高等学府之一……
```

---

# 当前实验配置

目前主要实验配置：

```python
ModelConfig(
    dim=512,
    n_layers=8,
    n_heads=8,
    n_kv_heads=4,
    max_seq_len=256,
)
```

训练策略：

* fp16 Mixed Precision Training
* Gradient Accumulation
* AdamW Optimizer
* Cosine Learning Rate Decay

---

# 后续计划

计划后续扩展：

* RAG（检索增强生成）
* 长期记忆（Long-term Memory）
* Agent Tool Calling
* LoRA / QLoRA
* Web Demo
* 向量数据库集成

---

# 参考项目与资料

本项目主要用于学习与工程实践，部分训练流程与实现参考了公开教程与开源项目。

相关项目：

* LLaMA
* TinyLlama
* nanoGPT
* https://github.com/datawhalechina/happy-llm/

使用数据集：

* SeqMonkey Open Corpus
* BelleGroup SFT Dataset

---

# 声明

本项目仅用于学习与研究用途，重点在于理解大语言模型训练与推理流程，不用于商业用途。

# 特别提醒
 
本项目的配置参数请自行调整，多卡分布式训练部分已被注释，默认采用单卡
