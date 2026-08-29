import torch
import random
import numpy as np
import logging
from logging import Logger
from pathlib import Path
import os
from typing import Optional


def set_random_seed(seed: int):
    """set random seed for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def samples_less_dataset(dataset, num_samples: int):
    """sample a smaller dataset from the original dataset"""
    if num_samples >= len(dataset):
        return dataset
    indices = np.random.choice(len(dataset), num_samples, replace=False)
    sampled_dataset = dataset.select(indices)
    return sampled_dataset


def _level_from_env(default: int = logging.INFO) -> int:
    env = os.getenv("LOG_LEVEL")
    if not env:
        return default
    env = env.strip()
    # try numeric
    try:
        return int(env)
    except ValueError:
        pass
    # try named level
    level = getattr(logging, env.upper(), None)
    if isinstance(level, int):
        return level
    return default


def get_logger(
    name: str = __name__, log_file: str = "temp.log", level: Optional[int] = None
) -> Logger:
    """Create or retrieve a logger that logs to both file and stdout.
    If level is None, read LOG_LEVEL env var (supports numeric or named levels), default INFO.
    """
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    resolved_level = level if level is not None else _level_from_env()

    Path(log_file).parent.mkdir(parents=True, exist_ok=True)
    logger.setLevel(resolved_level)

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(filename)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(formatter)
    file_handler.setLevel(resolved_level)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    console_handler.setLevel(resolved_level)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    logger.propagate = False
    return logger
