# 🧠 Activation（激活值）详解

> 从零开始理解 LLM 中的 Activation，以及它在 Refusal Direction 研究中的角色

---

## 1. 什么是 Activation？

在神经网络中，**Activation（激活值）** 是指数据在网络中流过每一层时产生的 **中间计算结果**。

一个简单的类比：

```
输入文本 → [嵌入层] → [第1层] → [第2层] → ... → [第L层] → 输出概率
              ↑          ↑          ↑                ↑
           这些中间值       全部都是      "Activation"       激活值
```

### 1.1 数学表示

对于一个 Transformer 模型，输入 token 序列 `(t₁, t₂, ..., tₙ)`，每个 token 在每一层都有一个对应的向量：

```
x_i^(l) ∈ R^{d_model}
```

- `i` = token 位置（第几个 token）
- `l` = 层号（第几层）
- `d_model` = 模型隐藏维度（如 Llama-3 8B 是 4096）

**这个向量 `x_i^(l)` 就是 Activation。**

### 1.2 Residual Stream（残差流）

Transformer 的核心设计是 **残差连接（Residual Connection）**。每一层的输出 = 上一层的输出 + 本层的贡献：

```python
# 伪代码：一层 Transformer 的计算
x_mid = x + Attention(x)     # 注意力层的贡献
x_next = x_mid + MLP(x_mid)  # MLP 层的贡献
```

可以把它想象成一条 **河流（Residual Stream）**：
- 每一层的 Attention 和 MLP 往这条河里 **注入新的信息**
- 信息沿着河流一路传递到最后
- 最终的 activation 包含了 **所有层累积的信息**

```
                  Attn₁  MLP₁   Attn₂  MLP₂         AttnL  MLPL
                   ↓      ↓      ↓      ↓             ↓      ↓
Embedding → [===河流===河流===河流===河流===  ...  ===河流===河流===] → Logits
                                                                    
               x^(1)    x^(2)         x^(3)               x^(L+1)
```

### 1.3 为什么 Activation 重要？

Activation 之所以重要，是因为 **模型的所有"想法"都编码在这些向量中**：

| 信息类型 | 编码位置 | 示例 |
|---------|---------|------|
| 语法信息 | 浅层 activation | 词性、句法结构 |
| 语义信息 | 中层 activation | 主题、情感 |
| 高级概念 | 深层 activation | "这个请求是否有害？" |

---

## 2. 线性表示假说（Linear Representation Hypothesis）

一个关键的发现是：LLM 把很多 **概念/特征** 编码为 activation 空间中的 **线性方向**。

```
例如在一个 4096 维的 activation 空间中：
- "情感" → 某个方向 v_sentiment ∈ R^4096
- "真实性" → 某个方向 v_truth ∈ R^4096
- "拒绝意图" → 某个方向 v_refusal ∈ R^4096（本论文的核心发现！）
```

这意味着：
- 一个 activation 在 `v_refusal` 方向上的 **投影越大** → 拒绝意图越强
- **擦除** 这个方向的分量 → 模型"忘记"了要拒绝
- **增强** 这个方向的分量 → 模型对无害请求也开始拒绝

---

## 3. Refusal Direction 论文中的两种 Activation 操作

### 3.1 Activation Addition（激活值加法）

在某一层的 activation 上 **加上** refusal direction 向量 `r`：

```python
# 效果：诱导拒绝
x_new = x_original + r

# x_original: 处理无害请求时的 activation
# r: refusal direction 向量
# x_new: 被修改后的 activation → 模型现在会拒绝这个无害请求
```

**操作位置：** 在 refusal direction 提取自的那一层(`l*`)，所有 token 位置

### 3.2 Directional Ablation（方向消融）

从所有层、所有位置的 activation 中 **投影掉** refusal direction 分量：

```python
# 效果：绕过拒绝
r_hat = r / ||r||  # 单位化
x_new = x - (r_hat · x) * r_hat  # 投影掉 r_hat 方向的分量

# 等价于：把 x 在 r_hat 方向上的分量设为 0
```

**操作位置：** 所有层、所有 token 位置、包括 Attention 输出后和 MLP 输出后

### 3.3 直觉理解

```
想象一个 2D 空间：
         ↑ r_hat (refusal direction)
         |
    拒绝区 |  • 有害请求的 activation
         |
---------+----------→ 其他维度
         |
    回答区 |  • 无害请求的 activation
         |

Ablation: 把所有点"压平"到水平线上 → 无法区分有害/无害
Addition: 把无害请求的点向上推 → 模型以为它们是有害的
```

---

## 4. Difference-in-Means：如何找到 Refusal Direction

```python
# 步骤 1: 收集 activation
harmful_activations = []
for prompt in harmful_prompts:  # 128 条有害指令
    x = model.get_activation(prompt, layer=l, position=i)
    harmful_activations.append(x)

harmless_activations = []
for prompt in harmless_prompts:  # 128 条无害指令
    x = model.get_activation(prompt, layer=l, position=i)
    harmless_activations.append(x)

# 步骤 2: 计算均值差 
μ = mean(harmful_activations)   # 有害请求的平均 activation
ν = mean(harmless_activations)  # 无害请求的平均 activation
r = μ - ν                       # 差值 = refusal direction 候选

# 步骤 3: 选择最优 (l*, i*)
# 对所有层 l 和 post-instruction token 位置 i
# 找到最有效的那个 r
```

**关键洞察：** 有害和无害指令的 activation 的 **均值差**，就指向了"拒绝方向"。

---

## 5. 与 Delta Activation 的联系

Delta Activations 论文也用了类似的 **差值思想**，但目的完全不同：

| | Refusal Direction | Delta Activations |
|--|-------------------|-------------------|
| **差什么** | harmful 均值 − harmless 均值 | finetuned model − base model |
| **输入** | 同一个模型，不同 prompt | 不同模型，相同 prompt |
| **目的** | 找特定概念的方向 | 表征模型的微调行为 |
| **用途** | 控制行为（加/减方向） | 聚类/检索/比较模型 |

两者的共同核心假设：**Activation 的差值蕴含了有意义的信号。**

---

## 6. 代码示例：提取 Activation

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_name = "gpt2"  # 用小模型演示
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name, output_hidden_states=True)

# 输入文本
text = "The capital of France is"
inputs = tokenizer(text, return_tensors="pt")

# 前向传播，获取所有层的 hidden states (activations)
with torch.no_grad():
    outputs = model(**inputs)

# outputs.hidden_states 是一个 tuple，长度 = 层数 + 1
# hidden_states[0] = embedding 层输出
# hidden_states[l] = 第 l 层输出
for l, hidden_state in enumerate(outputs.hidden_states):
    print(f"Layer {l}: shape = {hidden_state.shape}")
    # shape = (batch_size, seq_len, hidden_dim)
    # 例如 GPT-2: (1, 5, 768)

# 提取最后一层、最后一个 token 的 activation
last_layer_activation = outputs.hidden_states[-1][0, -1, :]
print(f"\nLast token activation: shape = {last_layer_activation.shape}")
# shape = (768,) ← 这就是一个 activation 向量
```
