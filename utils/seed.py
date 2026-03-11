"""
随机种子管理工具 - 确保实验可复现性
"""
import random
import numpy as np
import torch


def set_random_seed(seed: int) -> None:
    """
    设置全局随机种子，确保实验可复现。
    
    Args:
        seed: 随机种子值
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False