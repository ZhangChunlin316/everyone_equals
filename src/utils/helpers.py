"""
通用工具函数
"""

import os
import random
from typing import Any, Optional

import numpy as np
import torch


def seed_everything(seed: int = 42, deterministic: bool = False):
    """
    设置全局随机种子，确保实验可复现
    
    Args:
        seed: 随机种子
        deterministic: 是否启用确定性模式（会降低性能）
    """
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False


def count_parameters(model: torch.nn.Module, trainable_only: bool = True) -> dict:
    """
    统计模型参数量
    
    Args:
        model: PyTorch模型
        trainable_only: 是否只统计可训练参数
        
    Returns:
        包含参数统计的字典
    """
    if trainable_only:
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        return {
            "trainable_params": trainable,
            "total_params": total,
            "trainable_ratio": trainable / total if total > 0 else 0,
            "trainable_params_m": round(trainable / 1e6, 2),
            "total_params_b": round(total / 1e9, 2),
        }
    else:
        total = sum(p.numel() for p in model.parameters())
        return {
            "total_params": total,
            "total_params_b": round(total / 1e9, 2),
        }


def format_time(seconds: float) -> str:
    """
    格式化时间显示
    
    Args:
        seconds: 秒数
        
    Returns:
        格式化的时间字符串
    """
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        minutes = seconds / 60
        return f"{minutes:.1f}min"
    else:
        hours = seconds / 3600
        return f"{hours:.1f}h"


def get_model_size_gb(model: torch.nn.Module) -> float:
    """
    估算模型显存占用（GB）
    
    Args:
        model: PyTorch模型
        
    Returns:
        估算的显存占用（GB）
    """
    param_size = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_size = sum(b.numel() * b.element_size() for b in model.buffers())
    return (param_size + buffer_size) / (1024**3)


def safe_dict_get(d: dict, *keys, default: Any = None) -> Any:
    """
    安全地从嵌套字典中获取值
    
    Args:
        d: 字典
        *keys: 嵌套的键
        default: 默认值
        
    Returns:
        获取的值或默认值
    """
    result = d
    for key in keys:
        if isinstance(result, dict):
            result = result.get(key)
        else:
            return default
        if result is None:
            return default
    return result

