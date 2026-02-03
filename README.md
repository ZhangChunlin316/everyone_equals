# Everyone Equals - 法律大模型后训练框架

[![Python](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-Apache%202.0-green.svg)](LICENSE)

专为**法律领域**设计的大模型后训练框架，针对 **NVIDIA DGX Spark** 优化。

## ✨ 特性

- 🔧 **模块化设计**：数据处理、模型训练、评估完全解耦
- 📊 **大规模数据处理**：支持数据清洗、标注、质量检查
- 🚀 **前沿训练方法**：SFT、LoRA/QLoRA、DPO、ORPO
- ⚡ **针对DGX Spark优化**：BF16混合精度、DeepSpeed ZeRO
- 📈 **完整评估体系**：包含LLM-as-Judge评估

## 📁 项目结构

```
everyone_equals/
├── src/
│   ├── data/           # 数据处理模块
│   │   ├── loader.py   # 数据加载
│   │   ├── cleaner.py  # 数据清洗
│   │   ├── labeler.py  # 数据标注
│   │   └── sampler.py  # 采样和质量检查
│   ├── training/       # 训练模块
│   │   ├── sft_trainer.py   # SFT训练器
│   │   ├── dpo_trainer.py   # DPO/ORPO训练器
│   │   └── lora_config.py   # LoRA配置
│   ├── evaluation/     # 评估模块
│   │   ├── evaluator.py     # 评估器
│   │   └── metrics.py       # 评估指标
│   ├── utils/          # 工具模块
│   └── cli.py          # 命令行接口
├── configs/            # 配置文件
├── scripts/            # 训练脚本
├── data/               # 示例数据
└── tests/              # 测试代码
```

## 🚀 快速开始

### 安装

```bash
# 克隆项目
git clone https://github.com/your-repo/everyone_equals.git
cd everyone_equals

# 创建虚拟环境
python -m venv venv
source venv/bin/activate

# 安装依赖
pip install -e .
```

### 查看系统信息

```bash
legal-llm info
```

### 数据预处理

```bash
legal-llm preprocess data/raw.jsonl data/processed.jsonl
```

### 训练模型

```bash
# SFT训练
python scripts/train_sft.py --config configs/default.yaml

# DPO训练
python scripts/train_dpo.py --data data/preference.jsonl --method dpo
```

## 📊 数据格式

### SFT数据格式

```json
{
    "instruction": "解释什么是合同的要约",
    "input": "",
    "output": "要约是指一方当事人向另一方..."
}
```

### DPO偏好数据格式

```json
{
    "prompt": "租房合同到期后，房东不退押金怎么办？",
    "chosen": "如果房东无正当理由拒绝退还押金...",
    "rejected": "那你就去找房东要啊..."
}
```

## 🔧 配置说明

主要配置项在 `configs/default.yaml`：

| 配置项 | 说明 |
|-------|------|
| `model.name_or_path` | 基础模型路径 |
| `lora.r` | LoRA秩 |
| `sft.learning_rate` | 学习率 |
| `sft.max_seq_length` | 最大序列长度 |

## 📚 技术栈

- **训练框架**: Transformers + PEFT + TRL
- **数据处理**: Datasets + Ray Data
- **配置管理**: Hydra + OmegaConf
- **加速框架**: DeepSpeed + Accelerate
- **实验追踪**: Weights & Biases

## 🎯 训练方法

| 方法 | 说明 | 适用场景 |
|-----|------|---------|
| SFT | 监督微调 | 基础能力注入 |
| LoRA | 低秩适配 | 高效参数微调 |
| QLoRA | 量化LoRA | 显存受限场景 |
| DPO | 直接偏好优化 | 人类偏好对齐 |
| ORPO | 几率比偏好优化 | 单阶段偏好对齐 |

## 📄 许可证

Apache License 2.0
