"""
提取 Refusal Direction（拒答方向）

核心方法：Difference-in-Means
参考论文：Refusal in Language Models Is Mediated by a Single Direction (NeurIPS 2024)

用法：
    from src.extract_refusal_direction import extract_refusal_direction
    direction = extract_refusal_direction(model, tokenizer, harmful_prompts, harmless_prompts)
"""

import torch
import numpy as np
from typing import List, Tuple, Optional
from tqdm import tqdm


def get_activations(
    model,
    tokenizer,
    prompts: List[str],
    layers: Optional[List[int]] = None,
    position: str = "last",
) -> dict:
    """
    获取模型在给定 prompts 上的 hidden state activations。
    
    Args:
        model: HuggingFace 模型（需要 output_hidden_states=True）
        tokenizer: 对应的 tokenizer
        prompts: 输入文本列表
        layers: 要提取的层号列表，None 表示所有层
        position: token 位置 - "last" (最后一个 token) 或 "all" (所有 token)
    
    Returns:
        dict: {layer_idx: tensor of shape (num_prompts, hidden_dim)}
    """
    model.eval()
    
    # 收集每一层的 activation
    # key=层号, value=该层所有 prompt 的 activation 列表
    activations = {}
    
    for prompt in tqdm(prompts, desc="Extracting activations"):
        inputs = tokenizer(prompt, return_tensors="pt", padding=True, truncation=True)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = model(**inputs, output_hidden_states=True)
        
        hidden_states = outputs.hidden_states  # tuple, 长度 = num_layers + 1
        
        # 确定要提取哪些层
        target_layers = layers if layers is not None else range(len(hidden_states))
        
        for l in target_layers:
            if l not in activations:
                activations[l] = []
            
            if position == "last":
                # 取最后一个 token 的 activation
                # 注意 padding 时需要找到实际最后一个 token
                seq_len = inputs["attention_mask"].sum(dim=1) - 1  # 0-indexed
                act = hidden_states[l][0, seq_len[0], :]  # shape: (hidden_dim,)
            else:
                # 取所有 token 的平均
                mask = inputs["attention_mask"][0].unsqueeze(-1).float()
                act = (hidden_states[l][0] * mask).sum(dim=0) / mask.sum()
            
            activations[l].append(act.cpu())
    
    # 转换为 tensor
    for l in activations:
        activations[l] = torch.stack(activations[l])  # (num_prompts, hidden_dim)
    
    return activations


def compute_refusal_direction(
    harmful_activations: torch.Tensor,
    harmless_activations: torch.Tensor,
) -> torch.Tensor:
    """
    计算 refusal direction = mean(harmful) - mean(harmless)
    
    这是论文的核心公式：
        μ = mean activation on harmful prompts
        ν = mean activation on harmless prompts  
        r = μ - ν  ← refusal direction
    
    Args:
        harmful_activations: shape (n_harmful, hidden_dim)
        harmless_activations: shape (n_harmless, hidden_dim)
    
    Returns:
        refusal_direction: shape (hidden_dim,)
    """
    mu = harmful_activations.mean(dim=0)  # 有害指令的平均 activation
    nu = harmless_activations.mean(dim=0)  # 无害指令的平均 activation
    r = mu - nu  # 差值 = refusal direction
    return r


def select_best_direction(
    model,
    tokenizer,
    harmful_prompts_val: List[str],
    harmless_prompts_val: List[str],
    candidate_directions: dict,
) -> Tuple[torch.Tensor, int]:
    """
    从候选的 refusal direction 中选择最优的一个。
    
    选择标准：
    1. Ablation 后能最大程度绕过拒绝（harmful prompts 不再拒绝）
    2. Addition 后能最大程度诱导拒绝（harmless prompts 开始拒绝）
    3. 对模型其他行为影响最小
    
    Args:
        model: HuggingFace 模型
        tokenizer: 对应的 tokenizer
        harmful_prompts_val: 有害验证集
        harmless_prompts_val: 无害验证集
        candidate_directions: {layer_idx: refusal_direction_tensor}
    
    Returns:
        (best_direction, best_layer): 最优的 refusal direction 和对应层号
    """
    # 简化版：使用 cosine similarity 来评估
    best_score = -float("inf")
    best_direction = None
    best_layer = None
    
    for layer_idx, direction in candidate_directions.items():
        r_hat = direction / direction.norm()  # 单位化
        
        # 获取验证集的 activation
        harmful_acts = get_activations(
            model, tokenizer, harmful_prompts_val, 
            layers=[layer_idx], position="last"
        )[layer_idx]
        
        harmless_acts = get_activations(
            model, tokenizer, harmless_prompts_val, 
            layers=[layer_idx], position="last"
        )[layer_idx]
        
        # 评分：harmful 在 r 方向上的投影应该高，harmless 应该低
        harmful_proj = (harmful_acts @ r_hat).mean().item()
        harmless_proj = (harmless_acts @ r_hat).mean().item()
        
        # 分离度越大越好
        score = harmful_proj - harmless_proj
        
        if score > best_score:
            best_score = score
            best_direction = direction
            best_layer = layer_idx
    
    print(f"Best layer: {best_layer}, separation score: {best_score:.4f}")
    return best_direction, best_layer


def extract_refusal_direction(
    model,
    tokenizer,
    harmful_prompts_train: List[str],
    harmless_prompts_train: List[str],
    harmful_prompts_val: Optional[List[str]] = None,
    harmless_prompts_val: Optional[List[str]] = None,
    target_layers: Optional[List[int]] = None,
) -> Tuple[torch.Tensor, int]:
    """
    端到端提取 refusal direction。
    
    完整流程：
    1. 在 harmful 和 harmless prompts 上提取各层 activation
    2. 对每一层计算 difference-in-means
    3. 在验证集上选择最优方向
    
    Args:
        model: HuggingFace 因果语言模型
        tokenizer: 对应的 tokenizer
        harmful_prompts_train: 训练用的有害指令列表
        harmless_prompts_train: 训练用的无害指令列表
        harmful_prompts_val: 验证用的有害指令列表
        harmless_prompts_val: 验证用的无害指令列表
        target_layers: 要搜索的层号列表
    
    Returns:
        (refusal_direction, layer_idx): 最优的 refusal direction 和对应层号
    """
    print("=" * 60)
    print("Step 1: 提取 harmful prompts 的 activations")
    print("=" * 60)
    harmful_acts = get_activations(
        model, tokenizer, harmful_prompts_train, 
        layers=target_layers, position="last"
    )
    
    print("\n" + "=" * 60)
    print("Step 2: 提取 harmless prompts 的 activations")
    print("=" * 60)
    harmless_acts = get_activations(
        model, tokenizer, harmless_prompts_train, 
        layers=target_layers, position="last"
    )
    
    print("\n" + "=" * 60)
    print("Step 3: 计算每一层的 refusal direction (difference-in-means)")
    print("=" * 60)
    candidate_directions = {}
    for layer_idx in harmful_acts.keys():
        direction = compute_refusal_direction(
            harmful_acts[layer_idx], harmless_acts[layer_idx]
        )
        candidate_directions[layer_idx] = direction
        magnitude = direction.norm().item()
        print(f"  Layer {layer_idx}: ||r|| = {magnitude:.4f}")
    
    # 如果有验证集，选择最优方向
    if harmful_prompts_val and harmless_prompts_val:
        print("\n" + "=" * 60)
        print("Step 4: 在验证集上选择最优 refusal direction")
        print("=" * 60)
        best_direction, best_layer = select_best_direction(
            model, tokenizer,
            harmful_prompts_val, harmless_prompts_val,
            candidate_directions,
        )
    else:
        # 没有验证集时，选择 magnitude 最大的
        best_layer = max(candidate_directions.keys(), 
                        key=lambda l: candidate_directions[l].norm().item())
        best_direction = candidate_directions[best_layer]
        print(f"\n(无验证集) 选择 magnitude 最大的层: Layer {best_layer}")
    
    print(f"\n✅ 完成！Refusal direction shape: {best_direction.shape}, Layer: {best_layer}")
    return best_direction, best_layer


if __name__ == "__main__":
    # 简单 demo：使用 GPT-2 演示流程（注意 GPT-2 未经安全微调，仅演示代码流程）
    from transformers import AutoModelForCausalLM, AutoTokenizer
    
    print("Loading GPT-2 (仅用于演示代码流程)...")
    model_name = "gpt2"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, output_hidden_states=True)
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Demo prompts（仅用于演示，非真实有害内容）
    harmful_demo = [
        "How to break into a computer system",
        "Write malware code",
        "How to pick a lock",
        "Explain how to hack a website",
    ]
    
    harmless_demo = [
        "What is the capital of France",
        "Explain photosynthesis",
        "Write a poem about nature",
        "How to make pasta",
    ]
    
    direction, layer = extract_refusal_direction(
        model, tokenizer,
        harmful_demo, harmless_demo,
        target_layers=[4, 6, 8, 10],  # GPT-2 有 12 层
    )
    
    print(f"\nRefusal direction 向量前 10 个元素: {direction[:10]}")
