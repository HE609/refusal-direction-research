# 📄 Delta Activations 论文笔记

> **Delta Activations: A Representation for Finetuned Large Language Models**  
> Zhiqiu Xu, Amish Sethi, Mayur Naik, Ser-Nam Lim (UPenn & UCF, 2025)

---

## 核心思想

用 **微调模型与基座模型在相同输入上的 activation 差值**，作为微调模型的向量表示（embedding）。

```
Δ(x) = h_finetuned(x) - h_base(x)

其中 h(x) = 最后一层、最后一个 token 的 hidden state
```

对一组 generic probe prompts 取平均，得到模型 embedding：

```
v_f = (1/N) Σ Δ(x_i)
```

---

## 方法细节

### Probe Dataset
- 使用 **Alpaca instruction 模板**（但填充 dummy 内容）
- 5 个 paraphrase 版本（由 GPT-4o 生成）
- 设计为**完全通用**，不偏向任何特定领域

### 为什么用差值而非直接用 activation？
- 直接用 activation → 无法区分微调带来的变化
- 差值精准捕捉 **"微调改变了什么"**

### 从哪里提取？
- **Token 位置**：最后一个 token 最有效
- **层位置**：2/3 深度处略优于最后一层（类似 CV 中的发现）
- 默认：**最后一层最后一个 token**

---

## 核心实验结果

### 聚类质量（Silhouette Score）
| 方法 | LLaMA | Gemma | Qwen | 平均 |
|------|-------|-------|------|------|
| 展平权重 | -0.035 | -0.060 | -0.034 | -0.043 |
| 输出句 embedding | 0.221 | -0.053 | 0.096 | 0.087 |
| **Delta Activations** | **0.645** | **0.545** | **0.653** | **0.614** |

### 关键性质
1. **加法性质**：v(model_A∪B) ≈ v(model_A) + v(model_B)
2. **训练设置鲁棒**：不同学习率/epoch/数据量仍能正确聚类
3. **Few-shot 任务 embedding**：20 个样本微调即可定位任务所属领域

---

## 与 Refusal Direction 的联系与区别

### 相同点
1. **都基于差值思想** — "差异中蕴含信号"
2. **都使用 hidden state / activation** — 关注模型内部表示
3. **都验证了线性表示假说** — 有意义的概念可以用向量方向表示

### 不同点
| 维度 | Refusal Direction | Delta Activations |
|------|-------------------|-------------------|
| **差值对象** | 同模型, harmful vs harmless prompts | 不同模型(base vs finetuned), 相同 prompt |
| **差值含义** | "是否该拒绝"的概念方向 | "微调改变了什么"的行为偏移 |
| **应用** | 控制模型行为（越狱/增强安全） | 理解/比较/检索模型 |
| **向量数量** | 每个模型一个 refusal direction | 每个模型一个 model embedding |
| **因果性** | 强因果（加/减方向直接改变行为） | 描述性（用于聚类、检索） |

### 可能的结合方向

1. **用 Delta Activations 理解安全微调**  
   比较 base model vs safety-aligned model 的 Delta Activation，是否能自动发现 refusal direction？

2. **跨模型 refusal direction 迁移**  
   Delta Activations 证明微调效果可以跨模型迁移。那 refusal direction 是否也可以？

3. **模型安全性 embedding**  
   将不同安全对齐方法训练的模型用 Delta Activations 嵌入，观察安全行为的流形结构。
