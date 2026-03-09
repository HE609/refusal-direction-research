# 🔬 Refusal Direction Research

> 研究 LLM 拒答机制的内部表示 — 基于「Refusal in Language Models Is Mediated by a Single Direction」

## 📌 研究目标

本仓库围绕三个核心任务展开：

1. **理解 Activation** — 什么是 LLM 中的激活值？Residual Stream 如何工作？  
2. **跑通原始代码** — 复现 [refusal_direction](https://github.com/andyrdt/refusal_direction) 的核心实验  
3. **Delta Activation 分析** — 将 [Delta Activations](https://github.com/OscarXZQ/delta_activations) 的思想与 refusal direction 联系起来

## 📂 仓库结构

```
refusal-direction-research/
├── README.md                          # 本文件
├── requirements.txt                   # Python 依赖
├── docs/                             
│   ├── activation_explained.md        # Activation 概念详解
│   ├── refusal_direction_notes.md     # Refusal Direction 论文笔记
│   └── delta_activations_notes.md     # Delta Activations 论文笔记
├── src/                              
│   ├── extract_refusal_direction.py   # 提取 refusal direction 的核心代码
│   └── interventions.py              # Activation addition & Directional ablation
├── notebooks/                        
│   └── 01_activation_basics.py       # 交互式 Activation 演示脚本
└── papers/                           
    └── (放置论文 PDF)
```

## 🚀 快速开始

```bash
# 1. 克隆仓库
git clone <your-repo-url>
cd refusal-direction-research

# 2. 安装依赖
pip install -r requirements.txt

# 3. 阅读文档
# 从 docs/activation_explained.md 开始
```

## 📖 阅读顺序

1. `docs/activation_explained.md` — 先理解 Activation 基础概念
2. `docs/refusal_direction_notes.md` — 精读 Refusal Direction 论文
3. `src/extract_refusal_direction.py` — 看代码实现
4. `docs/delta_activations_notes.md` — 理解 Delta Activation 的联系

## 📚 参考论文

- [Refusal in Language Models Is Mediated by a Single Direction](https://arxiv.org/abs/2406.11717) (NeurIPS 2024)
- [Delta Activations: A Representation for Finetuned Large Language Models](https://github.com/OscarXZQ/delta_activations) (2025)

## License

Apache-2.0
