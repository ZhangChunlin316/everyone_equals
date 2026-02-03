"""
模型训练模块

支持多种后训练方法：
- SFT (Supervised Fine-Tuning): 监督微调
- LoRA/QLoRA: 低秩适配器微调
- DPO (Direct Preference Optimization): 直接偏好优化
- ORPO (Odds Ratio Preference Optimization): 几率比偏好优化
"""

from src.training.sft_trainer import SFTTrainerWrapper
from src.training.dpo_trainer import DPOTrainerWrapper
from src.training.lora_config import create_lora_config

__all__ = [
    "SFTTrainerWrapper",
    "DPOTrainerWrapper",
    "create_lora_config",
]

