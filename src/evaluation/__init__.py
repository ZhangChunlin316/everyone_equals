"""
模型评估模块

提供法律领域专用的评估能力：
- 通用语言能力评估
- 法律知识问答评估
- 法律文书生成评估
- LLM-as-Judge 评估
"""

from src.evaluation.evaluator import LegalEvaluator
from src.evaluation.metrics import compute_legal_metrics

__all__ = [
    "LegalEvaluator",
    "compute_legal_metrics",
]

