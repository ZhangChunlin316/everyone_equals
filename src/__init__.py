"""
Everyone Equals - 法律领域大模型后训练框架
Legal LLM Post-Training Framework

本框架专为法律领域大模型后训练设计，支持：
- 大规模数据处理与清洗
- 数据质量检测与标注
- 多种后训练方法（SFT、LoRA、DPO等）
- 针对NVIDIA DGX Spark优化
"""

__version__ = "0.1.0"
__author__ = "everyone_equals team"

from src.utils.logger import setup_logger

# 设置默认日志
logger = setup_logger()

