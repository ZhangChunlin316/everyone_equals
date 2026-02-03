"""
日志管理模块

使用 loguru 提供结构化日志，支持：
- 控制台彩色输出
- 文件日志轮转
- 分布式训练日志过滤
"""

import sys
from pathlib import Path
from typing import Optional

from loguru import logger


def setup_logger(
    log_dir: Optional[str] = None,
    log_level: str = "INFO",
    rotation: str = "100 MB",
    retention: str = "7 days",
    distributed_rank: int = 0,
) -> "logger":
    """
    配置并返回日志器
    
    Args:
        log_dir: 日志文件目录，None则只输出到控制台
        log_level: 日志级别 (DEBUG, INFO, WARNING, ERROR)
        rotation: 日志文件轮转大小
        retention: 日志文件保留时间
        distributed_rank: 分布式训练的进程rank，只有rank=0输出日志
        
    Returns:
        配置好的logger实例
    """
    # 移除默认处理器
    logger.remove()
    
    # 分布式训练时只有主进程输出日志
    if distributed_rank != 0:
        return logger
    
    # 控制台日志格式（带颜色）
    console_format = (
        "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
        "<level>{level: <8}</level> | "
        "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | "
        "<level>{message}</level>"
    )
    
    # 添加控制台处理器
    logger.add(
        sys.stderr,
        format=console_format,
        level=log_level,
        colorize=True,
        enqueue=True,  # 线程安全
    )
    
    # 添加文件处理器
    if log_dir:
        log_path = Path(log_dir)
        log_path.mkdir(parents=True, exist_ok=True)
        
        # 文件日志格式（无颜色）
        file_format = (
            "{time:YYYY-MM-DD HH:mm:ss} | "
            "{level: <8} | "
            "{name}:{function}:{line} | "
            "{message}"
        )
        
        # 普通日志文件
        logger.add(
            log_path / "train_{time:YYYY-MM-DD}.log",
            format=file_format,
            level=log_level,
            rotation=rotation,
            retention=retention,
            encoding="utf-8",
            enqueue=True,
        )
        
        # 错误日志单独记录
        logger.add(
            log_path / "error_{time:YYYY-MM-DD}.log",
            format=file_format,
            level="ERROR",
            rotation=rotation,
            retention=retention,
            encoding="utf-8",
            enqueue=True,
        )
    
    logger.info(f"日志系统初始化完成 | 日志级别: {log_level}")
    return logger


def get_logger(name: str = "everyone_equals") -> "logger":
    """
    获取日志器实例
    
    Args:
        name: 日志器名称
        
    Returns:
        logger实例
    """
    return logger.bind(name=name)

