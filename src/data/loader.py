"""
数据加载模块

支持多种数据源的加载：
- 本地文件（JSON, JSONL, CSV, Parquet）
- HuggingFace Datasets
- 自定义数据格式

设计理念：使用 HuggingFace Datasets 的内存映射技术处理大规模数据
"""

from pathlib import Path
from typing import Optional, Union, List, Dict, Any

from datasets import Dataset, load_dataset, concatenate_datasets
from loguru import logger


class DataLoader:
    """
    法律数据加载器
    
    支持加载多种格式的法律数据，自动转换为统一格式。
    使用内存映射技术，可处理超大规模数据集。
    """
    
    # 支持的文件格式
    SUPPORTED_FORMATS = {".json", ".jsonl", ".csv", ".parquet", ".arrow"}
    
    def __init__(
        self,
        cache_dir: Optional[str] = None,
        num_proc: int = 4,
    ):
        """
        初始化数据加载器
        
        Args:
            cache_dir: 数据缓存目录
            num_proc: 并行处理进程数
        """
        self.cache_dir = cache_dir
        self.num_proc = num_proc
        logger.info(f"DataLoader初始化 | 缓存目录: {cache_dir} | 并行进程: {num_proc}")
    
    def load_from_file(
        self,
        file_path: Union[str, Path],
        split: Optional[str] = None,
        **kwargs,
    ) -> Dataset:
        """
        从本地文件加载数据
        
        Args:
            file_path: 文件路径
            split: 数据集划分
            **kwargs: 传递给load_dataset的额外参数
            
        Returns:
            Dataset: 加载的数据集
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"文件不存在: {file_path}")
        
        suffix = file_path.suffix.lower()
        if suffix not in self.SUPPORTED_FORMATS:
            raise ValueError(f"不支持的文件格式: {suffix}，支持: {self.SUPPORTED_FORMATS}")
        
        logger.info(f"加载本地文件: {file_path}")
        
        # 根据文件类型选择加载方式
        if suffix == ".jsonl":
            dataset = load_dataset(
                "json", 
                data_files=str(file_path),
                cache_dir=self.cache_dir,
                **kwargs,
            )
        elif suffix == ".json":
            dataset = load_dataset(
                "json",
                data_files=str(file_path),
                cache_dir=self.cache_dir,
                **kwargs,
            )
        elif suffix == ".csv":
            dataset = load_dataset(
                "csv",
                data_files=str(file_path),
                cache_dir=self.cache_dir,
                **kwargs,
            )
        elif suffix == ".parquet":
            dataset = load_dataset(
                "parquet",
                data_files=str(file_path),
                cache_dir=self.cache_dir,
                **kwargs,
            )
        else:  # .arrow
            dataset = Dataset.from_file(str(file_path))
        
        # 处理返回的DatasetDict
        if hasattr(dataset, "keys"):
            if split and split in dataset:
                dataset = dataset[split]
            else:
                # 默认取第一个split
                first_key = list(dataset.keys())[0]
                dataset = dataset[first_key]
        
        logger.info(f"加载完成 | 样本数: {len(dataset)} | 列: {dataset.column_names}")
        return dataset
    
    def load_from_huggingface(
        self,
        dataset_name: str,
        subset: Optional[str] = None,
        split: str = "train",
        **kwargs,
    ) -> Dataset:
        """
        从HuggingFace Hub加载数据集
        
        Args:
            dataset_name: 数据集名称（如 "BAAI/IndustryCorpus2"）
            subset: 数据集子集
            split: 数据划分
            **kwargs: 额外参数
            
        Returns:
            加载的数据集
        """
        logger.info(f"从HuggingFace加载: {dataset_name} | 子集: {subset} | 划分: {split}")
        
        dataset = load_dataset(
            dataset_name,
            name=subset,
            split=split,
            cache_dir=self.cache_dir,
            **kwargs,
        )
        
        logger.info(f"加载完成 | 样本数: {len(dataset)} | 列: {dataset.column_names}")
        return dataset
    
    def load_multiple(
        self,
        sources: List[Dict[str, Any]],
        merge: bool = True,
    ) -> Union[Dataset, List[Dataset]]:
        """
        加载多个数据源
        
        Args:
            sources: 数据源列表，每个元素是包含 'type', 'path' 等键的字典
            merge: 是否合并为单个数据集
            
        Returns:
            合并后的数据集或数据集列表
        """
        datasets = []
        
        for source in sources:
            source_type = source.get("type", "file")
            
            if source_type == "file":
                ds = self.load_from_file(source["path"], **source.get("kwargs", {}))
            elif source_type == "huggingface":
                ds = self.load_from_huggingface(
                    source["name"],
                    subset=source.get("subset"),
                    split=source.get("split", "train"),
                    **source.get("kwargs", {}),
                )
            else:
                raise ValueError(f"不支持的数据源类型: {source_type}")
            
            datasets.append(ds)
        
        if merge and len(datasets) > 1:
            logger.info(f"合并 {len(datasets)} 个数据集")
            return concatenate_datasets(datasets)
        elif merge and len(datasets) == 1:
            return datasets[0]
        
        return datasets

