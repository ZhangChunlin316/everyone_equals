"""
设备管理模块

针对NVIDIA DGX Spark优化的设备检测与分布式设置
"""

import os
from dataclasses import dataclass
from typing import Optional

import torch


@dataclass
class DeviceInfo:
    """设备信息数据类"""
    device_type: str  # cuda, cpu
    device_count: int
    device_name: str
    total_memory_gb: float
    compute_capability: Optional[str] = None
    is_dgx_spark: bool = False


def get_device_info() -> DeviceInfo:
    """
    获取当前设备信息
    
    Returns:
        DeviceInfo: 包含设备详细信息的数据类
    """
    if torch.cuda.is_available():
        device_count = torch.cuda.device_count()
        device_name = torch.cuda.get_device_name(0)
        total_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        
        # 获取计算能力
        major, minor = torch.cuda.get_device_capability(0)
        compute_capability = f"{major}.{minor}"
        
        # 检测是否为DGX Spark (GB10芯片，计算能力12.x)
        is_dgx_spark = major >= 12 or "GB10" in device_name or "Blackwell" in device_name
        
        return DeviceInfo(
            device_type="cuda",
            device_count=device_count,
            device_name=device_name,
            total_memory_gb=round(total_memory, 2),
            compute_capability=compute_capability,
            is_dgx_spark=is_dgx_spark,
        )
    else:
        return DeviceInfo(
            device_type="cpu",
            device_count=0,
            device_name="CPU",
            total_memory_gb=0.0,
        )


def setup_distributed(
    backend: str = "nccl",
    init_method: str = "env://",
) -> tuple[int, int, int]:
    """
    设置分布式训练环境
    
    Args:
        backend: 通信后端，默认nccl（GPU）
        init_method: 初始化方法
        
    Returns:
        tuple: (local_rank, world_size, global_rank)
    """
    # 从环境变量获取分布式配置
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    global_rank = int(os.environ.get("RANK", 0))
    
    if world_size > 1:
        torch.distributed.init_process_group(
            backend=backend,
            init_method=init_method,
        )
        torch.cuda.set_device(local_rank)
    
    return local_rank, world_size, global_rank


def cleanup_distributed():
    """清理分布式训练环境"""
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


def get_optimal_dtype(device_info: Optional[DeviceInfo] = None) -> torch.dtype:
    """
    根据设备选择最优数据类型
    
    DGX Spark (GB10) 支持 FP4/FP8，但当前PyTorch主要使用BF16
    
    Args:
        device_info: 设备信息，None则自动获取
        
    Returns:
        推荐的数据类型
    """
    if device_info is None:
        device_info = get_device_info()
    
    if device_info.device_type == "cuda":
        # Ampere (8.x) 及以上支持 BF16
        if device_info.compute_capability:
            major = int(device_info.compute_capability.split(".")[0])
            if major >= 8:
                return torch.bfloat16
        return torch.float16
    
    return torch.float32

