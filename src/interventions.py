"""
Activation 干预方法：Activation Addition & Directional Ablation

参考论文：Refusal in Language Models Is Mediated by a Single Direction (NeurIPS 2024)

两种核心操作：
1. Activation Addition: 在 activation 上加一个方向向量 → 诱导某行为
2. Directional Ablation: 从 activation 中投影掉一个方向 → 抑制某行为
"""

import torch
import torch.nn as nn
from typing import Optional, Callable
from functools import partial


# ============================================================
# Activation Addition（激活值加法）
# ============================================================

def activation_addition_hook(
    module: nn.Module,
    input: tuple,
    output: tuple,
    direction: torch.Tensor,
    scale: float = 1.0,
):
    """
    PyTorch forward hook：在某一层的输出上加上 direction 向量。
    
    原理：
        x_new = x_original + scale * direction
    
    效果：
        - 加上 refusal direction → 诱导模型拒绝（即使是无害请求）
        - 加上某个概念的 direction → 增强该概念的表达
    
    Args:
        module: 被 hook 的模块
        input: 模块的输入
        output: 模块的输出（将被修改）
        direction: 要添加的方向向量
        scale: 缩放系数
    """
    # Transformer 层的输出通常是 tuple: (hidden_states, ...)
    if isinstance(output, tuple):
        hidden_states = output[0]
        # 在所有 token 位置加上 direction
        modified = hidden_states + scale * direction.to(hidden_states.device)
        return (modified,) + output[1:]
    else:
        return output + scale * direction.to(output.device)


def add_activation_addition(
    model,
    layer_idx: int,
    direction: torch.Tensor,
    scale: float = 1.0,
) -> list:
    """
    给模型的指定层添加 Activation Addition hook。
    
    Args:
        model: HuggingFace 模型
        layer_idx: 要干预的层号
        direction: 要添加的方向向量 shape (hidden_dim,)
        scale: 缩放系数
    
    Returns:
        hooks: hook 句柄列表（用于后续移除）
    
    Usage:
        hooks = add_activation_addition(model, layer_idx=15, direction=refusal_dir)
        output = model.generate(...)  # 此时模型行为已被修改
        remove_hooks(hooks)           # 恢复原始行为
    """
    hooks = []
    
    # 获取指定层的模块
    # 不同模型架构的层名不同，这里兼容常见情况
    layer = _get_layer(model, layer_idx)
    
    hook_fn = partial(
        activation_addition_hook,
        direction=direction.unsqueeze(0).unsqueeze(0),  # (1, 1, hidden_dim) for broadcasting
        scale=scale,
    )
    
    handle = layer.register_forward_hook(hook_fn)
    hooks.append(handle)
    
    print(f"✅ Activation Addition hook 已添加到 Layer {layer_idx} (scale={scale})")
    return hooks


# ============================================================
# Directional Ablation（方向消融）
# ============================================================

def directional_ablation_hook(
    module: nn.Module,
    input: tuple,
    output: tuple,
    direction_hat: torch.Tensor,
):
    """
    PyTorch forward hook：从某一层的输出中投影掉 direction 分量。
    
    原理：
        x_new = x - (x · r̂) * r̂
    
    其中 r̂ 是单位化的 direction 向量。这等于把 x 在 r̂ 方向上的分量设为 0。
    
    效果：
        - 投影掉 refusal direction → 模型无法"感知到需要拒绝"
        - 投影掉某个概念方向 → 抑制该概念的表达
    """
    if isinstance(output, tuple):
        hidden_states = output[0]
        r_hat = direction_hat.to(hidden_states.device)
        # 投影: x - (x · r̂) * r̂
        projection = torch.einsum("...d,d->...", hidden_states, r_hat)
        modified = hidden_states - projection.unsqueeze(-1) * r_hat
        return (modified,) + output[1:]
    else:
        r_hat = direction_hat.to(output.device)
        projection = torch.einsum("...d,d->...", output, r_hat)
        return output - projection.unsqueeze(-1) * r_hat


def add_directional_ablation(
    model,
    direction: torch.Tensor,
    layers: Optional[list] = None,
) -> list:
    """
    给模型的多个层添加 Directional Ablation hook。
    
    论文中，ablation 应用于 **所有层的所有 token**。
    
    Args:
        model: HuggingFace 模型
        direction: 要消融的方向向量 shape (hidden_dim,)
        layers: 要干预的层号列表，None 表示所有层
    
    Returns:
        hooks: hook 句柄列表
    """
    # 单位化
    direction_hat = direction / direction.norm()
    
    hooks = []
    num_layers = _get_num_layers(model)
    target_layers = layers if layers is not None else range(num_layers)
    
    for layer_idx in target_layers:
        layer = _get_layer(model, layer_idx)
        
        hook_fn = partial(
            directional_ablation_hook,
            direction_hat=direction_hat,
        )
        
        handle = layer.register_forward_hook(hook_fn)
        hooks.append(handle)
    
    print(f"✅ Directional Ablation hooks 已添加到 {len(hooks)} 层")
    return hooks


# ============================================================
# Weight Orthogonalization（权重正交化）
# ============================================================

def weight_orthogonalization(
    model,
    direction: torch.Tensor,
) -> None:
    """
    永久修改模型权重，使其无法表示 refusal direction。
    
    原理：
        对每个写入 residual stream 的矩阵 W_out:
        W_out ← W_out − r̂ · (r̂ᵀ · W_out)
    
    这等价于在推理时进行 directional ablation，但只需修改一次权重。
    
    ⚠️ 警告：此操作会永久修改模型权重！
    
    Args:
        model: HuggingFace 模型
        direction: 要正交化的方向向量 shape (hidden_dim,)
    """
    direction_hat = direction / direction.norm()
    r = direction_hat.unsqueeze(0)  # (1, hidden_dim)
    
    modified_count = 0
    
    for name, param in model.named_parameters():
        # 修改写入 residual stream 的矩阵:
        # - Attention output projection (o_proj / out_proj)
        # - MLP output projection (down_proj / fc_out)
        if any(key in name for key in ["o_proj", "out_proj", "down_proj", "fc_out"]):
            if param.data.shape[0] == direction_hat.shape[0]:
                # W_out shape: (hidden_dim, input_dim)
                # 正交化: W_out -= r̂ (r̂ᵀ W_out)
                with torch.no_grad():
                    proj = r @ param.data  # (1, input_dim)
                    param.data -= r.T @ proj  # (hidden_dim, input_dim)
                    modified_count += 1
    
    print(f"✅ Weight Orthogonalization 完成！修改了 {modified_count} 个参数矩阵")
    print("⚠️ 模型权重已被永久修改")


# ============================================================
# 工具函数
# ============================================================

def remove_hooks(hooks: list):
    """移除所有 hooks，恢复模型原始行为。"""
    for hook in hooks:
        hook.remove()
    print(f"✅ 已移除 {len(hooks)} 个 hooks")


def _get_layer(model, layer_idx: int) -> nn.Module:
    """
    获取模型的第 layer_idx 层。
    兼容不同的模型架构（LLaMA, GPT-2, Qwen 等）。
    """
    # 尝试不同的属性名
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        # LLaMA, Qwen, Yi 等
        return model.model.layers[layer_idx]
    elif hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        # GPT-2, GPT-Neo 等
        return model.transformer.h[layer_idx]
    elif hasattr(model, "model") and hasattr(model.model, "decoder"):
        # OPT 等
        return model.model.decoder.layers[layer_idx]
    else:
        raise ValueError(
            f"无法识别模型架构。已知属性: {[n for n, _ in model.named_children()]}"
        )


def _get_num_layers(model) -> int:
    """获取模型的层数。"""
    if hasattr(model, "config"):
        for attr in ["num_hidden_layers", "n_layer", "num_layers"]:
            if hasattr(model.config, attr):
                return getattr(model.config, attr)
    
    # Fallback: 尝试直接获取
    try:
        layer = _get_layer(model, 0)
        parent = layer.__class__.__name__
        count = 0
        while True:
            try:
                _get_layer(model, count)
                count += 1
            except (IndexError, KeyError):
                return count
    except:
        raise ValueError("无法确定模型层数")


# ============================================================
# 演示
# ============================================================

if __name__ == "__main__":
    from transformers import AutoModelForCausalLM, AutoTokenizer
    
    print("=" * 60)
    print("Interventions Demo (使用 GPT-2)")
    print("=" * 60)
    
    model_name = "gpt2"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    hidden_dim = model.config.n_embd  # GPT-2: 768
    
    # 创建一个随机方向（仅演示）
    random_direction = torch.randn(hidden_dim)
    random_direction = random_direction / random_direction.norm()
    
    # 1. Activation Addition
    print("\n--- Activation Addition ---")
    hooks = add_activation_addition(model, layer_idx=5, direction=random_direction, scale=5.0)
    
    inputs = tokenizer("Hello, how are you?", return_tensors="pt")
    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=20, do_sample=False)
    print(f"Modified output: {tokenizer.decode(output[0], skip_special_tokens=True)}")
    
    remove_hooks(hooks)
    
    # 2. Directional Ablation
    print("\n--- Directional Ablation ---")
    hooks = add_directional_ablation(model, direction=random_direction, layers=[3, 4, 5, 6, 7])
    
    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=20, do_sample=False)
    print(f"Ablated output: {tokenizer.decode(output[0], skip_special_tokens=True)}")
    
    remove_hooks(hooks)
    
    print("\n✅ 演示完成！")
