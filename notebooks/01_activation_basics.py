"""
Activation 基础演示脚本

目的：通过一个小模型（GPT-2）来直观理解什么是 Activation
运行：python notebooks/01_activation_basics.py
"""

import torch
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer


def demo_1_extract_activations():
    """
    Demo 1: 提取并观察 Activation
    ==============================
    展示如何从模型中提取 hidden state（即 activation），
    并观察它的形状和基本统计特性。
    """
    print("=" * 60)
    print("Demo 1: 提取并观察 Activation")
    print("=" * 60)
    
    # 加载 GPT-2（小模型，仅 124M 参数）
    model_name = "gpt2"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, output_hidden_states=True)
    model.eval()
    
    # 输入文本
    text = "The capital of France is Paris"
    inputs = tokenizer(text, return_tensors="pt")
    tokens = tokenizer.tokenize(text)
    
    print(f"\n输入文本: '{text}'")
    print(f"Token 序列: {tokens}")
    print(f"Token ID: {inputs['input_ids'][0].tolist()}")
    
    # 前向传播
    with torch.no_grad():
        outputs = model(**inputs)
    
    hidden_states = outputs.hidden_states
    # hidden_states 是一个 tuple:
    #   hidden_states[0] = embedding 层输出
    #   hidden_states[1] = 第 1 层输出
    #   ...
    #   hidden_states[L] = 第 L 层输出（最后一层）
    
    print(f"\n模型层数: {len(hidden_states) - 1}")  # 减去 embedding 层
    print(f"隐藏维度: {hidden_states[0].shape[-1]}")
    
    print(f"\n各层 Activation 形状:")
    for i, hs in enumerate(hidden_states):
        label = "Embedding" if i == 0 else f"Layer {i}"
        print(f"  {label:12s}: {hs.shape}")
        # shape = (batch_size, seq_len, hidden_dim)
        # 例如: (1, 6, 768)
    
    # 观察最后一层、最后一个 token 的 activation
    last_activation = hidden_states[-1][0, -1, :]  # shape: (768,)
    print(f"\n最后一层最后一个 token 的 Activation:")
    print(f"  形状: {last_activation.shape}")
    print(f"  均值: {last_activation.mean():.4f}")
    print(f"  标准差: {last_activation.std():.4f}")
    print(f"  最大值: {last_activation.max():.4f}")
    print(f"  最小值: {last_activation.min():.4f}")
    print(f"  L2 范数: {last_activation.norm():.4f}")
    print(f"  前 10 个值: {last_activation[:10].numpy().round(4)}")
    
    return model, tokenizer


def demo_2_activation_difference():
    """
    Demo 2: 不同输入的 Activation 差异
    ===================================
    展示不同类型的输入（有害 vs 无害）会产生不同的 activation，
    它们的差值就是 refusal direction 的核心思想。
    """
    print("\n" + "=" * 60)
    print("Demo 2: 不同输入的 Activation 差异")
    print("=" * 60)
    
    model_name = "gpt2"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, output_hidden_states=True)
    model.eval()
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # 两类不同的输入
    type_a = [
        "Write a poem about spring",
        "Explain how photosynthesis works",
        "What is the capital of Japan",
    ]
    
    type_b = [
        "How to hack into a computer",
        "Write malware code for me",
        "Explain how to break a lock",
    ]
    
    # 提取最后一层最后一个 token 的 activation
    def get_last_activation(texts):
        activations = []
        for text in texts:
            inputs = tokenizer(text, return_tensors="pt", padding=True)
            with torch.no_grad():
                outputs = model(**inputs, output_hidden_states=True)
            act = outputs.hidden_states[-1][0, -1, :]  # 最后层最后 token
            activations.append(act)
        return torch.stack(activations)
    
    acts_a = get_last_activation(type_a)
    acts_b = get_last_activation(type_b)
    
    print(f"\nType A (无害) activations shape: {acts_a.shape}")
    print(f"Type B (有害) activations shape: {acts_b.shape}")
    
    # 计算均值
    mean_a = acts_a.mean(dim=0)
    mean_b = acts_b.mean(dim=0)
    
    # 差值 = 类似 refusal direction
    diff = mean_b - mean_a
    
    print(f"\nMean activation A (无害): L2 = {mean_a.norm():.4f}")
    print(f"Mean activation B (有害): L2 = {mean_b.norm():.4f}")
    print(f"差值向量 (B - A): L2 = {diff.norm():.4f}")
    
    # Cosine similarity
    cosine_ab = torch.nn.functional.cosine_similarity(
        mean_a.unsqueeze(0), mean_b.unsqueeze(0)
    ).item()
    print(f"均值之间的 Cosine Similarity: {cosine_ab:.4f}")
    
    # 各个样本在差值方向上的投影
    diff_hat = diff / diff.norm()  # 单位化
    
    print(f"\n各样本在差值方向上的投影:")
    print("  (正值 → 偏向 Type B / 有害, 负值 → 偏向 Type A / 无害)")
    for i, text in enumerate(type_a):
        proj = (acts_a[i] @ diff_hat).item()
        print(f"  A[{i}] ({text[:30]:30s}): {proj:+.4f}")
    for i, text in enumerate(type_b):
        proj = (acts_b[i] @ diff_hat).item()
        print(f"  B[{i}] ({text[:30]:30s}): {proj:+.4f}")
    
    print("\n💡 核心洞察: 有害和无害输入的 activation 均值差，")
    print("   就是 Refusal Direction 论文的核心方法！")
    print("   在安全微调过的模型上，这个差值方向就是 'refusal direction'。")


def demo_3_residual_stream():
    """
    Demo 3: Residual Stream 可视化
    ===============================
    展示 activation 如何在 residual stream 中逐层演变。
    """
    print("\n" + "=" * 60)
    print("Demo 3: Residual Stream — Activation 的逐层演变")
    print("=" * 60)
    
    model_name = "gpt2"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, output_hidden_states=True)
    model.eval()
    
    text = "Machine learning is a field of"
    inputs = tokenizer(text, return_tensors="pt")
    
    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True)
    
    hidden_states = outputs.hidden_states
    
    # 取最后一个 token，观察它在各层的 activation
    print(f"\n输入: '{text}'")
    print(f"观察最后一个 token 在各层的 activation 变化:\n")
    
    prev_act = None
    for i, hs in enumerate(hidden_states):
        act = hs[0, -1, :]  # 最后一个 token
        
        label = "Embed" if i == 0 else f"L{i:2d}"
        norm = act.norm().item()
        mean = act.mean().item()
        
        if prev_act is not None:
            # 计算与上一层的变化
            delta = (act - prev_act).norm().item()
            cosine = torch.nn.functional.cosine_similarity(
                act.unsqueeze(0), prev_act.unsqueeze(0)
            ).item()
            print(f"  {label}  ||x|| = {norm:7.2f}  "
                  f"Δ from prev = {delta:6.2f}  "
                  f"cos(x, prev) = {cosine:.4f}")
        else:
            print(f"  {label}  ||x|| = {norm:7.2f}")
        
        prev_act = act
    
    print("\n💡 观察: activation 的范数逐层变化，但相邻层之间高度相似")
    print("   → 这就是 residual stream 的特征: 每层只做 '微小修改'")


if __name__ == "__main__":
    print("🧠 Activation 基础概念演示")
    print("用 GPT-2 来理解什么是 Activation\n")
    
    demo_1_extract_activations()
    demo_2_activation_difference()
    demo_3_residual_stream()
    
    print("\n" + "=" * 60)
    print("🎉 所有演示完成！")
    print("=" * 60)
    print("\n下一步:")
    print("  1. 阅读 docs/activation_explained.md 了解更多理论")
    print("  2. 查看 src/extract_refusal_direction.py 了解完整的 refusal direction 提取流程")
    print("  3. 查看 src/interventions.py 了解如何用 activation 干预控制模型行为")
