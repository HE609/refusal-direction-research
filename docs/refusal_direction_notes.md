# 📄 Refusal Direction 论文笔记

> **Refusal in Language Models Is Mediated by a Single Direction**  
> Andy Arditi et al. (NeurIPS 2024)

---

## 一句话总结

Chat 模型的"拒绝回答"行为，在激活空间中仅由 **一个一维方向（refusal direction）** 介导。
擦除该方向→拒绝消失；添加该方向→无害请求也被拒绝。

---

## 核心方法

### 1. 数据准备
- D_harmful: 128 条有害指令（AdvBench, MaliciousInstruct, TDC2023, HarmBench）
- D_harmless: 128 条无害指令（Alpaca）
- 验证集各 32 条

### 2. 提取 Refusal Direction
```
r = mean(harmful_activations) - mean(harmless_activations)
```
对每一层 × 每个 post-instruction token position 计算候选，验证集选最优。

### 3. 两种干预
- **Directional Ablation**: 投影掉 r̂ → 绕过拒绝
- **Activation Addition**: 加上 r → 诱导拒绝

### 4. Weight Orthogonalization
将 ablation 等价为永久权重修改：`W_out ← W_out − r̂(r̂ᵀW_out)`

---

## 关键实验结果

| 实验 | 结果 |
|------|------|
| Ablation on JailbreakBench | 13 个模型拒绝率从 ~100% → ~0% |
| Addition on Alpaca | 无害请求被拒绝 |
| HarmBench ASR | 与 GCG 持平，远优于需要有害数据的微调方法 |
| 模型能力（MMLU,ARC,GSM8K） | 几乎无损 |
| TruthfulQA | 下降 1-3.5%（因涉及拒绝相关场景） |

## 对抗后缀机制
- 对抗后缀**抑制** refusal direction 的表达
- 机制：**劫持** top-8 注意力头的注意力，从指令区转移到后缀区

## 启示
当前安全微调极其脆弱——rank-1 权重编辑 + <$5 计算成本即可破防。
