"""
数据加载模块 - 支持多种数据格式的加载
"""
import os
from typing import Tuple, List, Any, Union
import numpy as np
import pandas as pd
import scipy.sparse as sp
import scipy.io as sio
import torch

try:
    from raw_data_loader import LLMGNNDataLoader
    LLMGNN_AVAILABLE = True
except ImportError:
    LLMGNN_AVAILABLE = False
    LLMGNNDataLoader = None


def load_mat_dataset(
    dataset: str, 
    data_dir: str = "./data"
) -> Tuple[sp.csr_matrix, np.ndarray, List[str]]:
    """
    加载 .mat 格式的数据集。
    
    Args:
        dataset: 数据集名称
        data_dir: 数据目录路径
        
    Returns:
        adj: 邻接矩阵 (CSR 格式)
        labels: 异常标签
        texts: 节点文本列表
    """
    mat_path = os.path.join(data_dir, dataset, f"{dataset}.mat")
    csv_path = os.path.join(data_dir, dataset, f"{dataset}.csv")
    
    print(f"Loading {dataset} from .mat files...")
    
    # 加载图结构
    data = sio.loadmat(mat_path)
    network = data.get('Network') or data.get('A')
    adj = sp.csr_matrix(network)
    
    # 加载标签
    label = data.get('Label') or data.get('gnd')
    ano_labels = np.squeeze(np.array(label))
    
    # 加载文本
    try:
        text_df = pd.read_csv(csv_path)
        text_list = text_df['text'].tolist()
    except Exception:
        text_df = pd.read_csv(csv_path, header=None)
        text_list = text_df[0].tolist()
    
    return adj, ano_labels, text_list


def load_llmgnn_dataset(
    dataset: str,
    data_dir: str = "data/raw"
) -> Tuple[Any, np.ndarray, List[str], str]:
    """
    使用 LLMGNNDataLoader 加载数据集。
    
    Args:
        dataset: 数据集名称
        data_dir: 数据目录路径
        
    Returns:
        edge_index: 边索引
        labels: 异常标签
        texts: 处理后的文本
        data_type: 数据类型标识
    """
    if not LLMGNN_AVAILABLE:
        raise ImportError("LLMGNNDataLoader not found. Please install the module.")
    
    loader = LLMGNNDataLoader(data_dir=data_dir)
    data = loader.load_dataset(dataset, is_map_label=False)
    
    return data.edge_index, data.anomaly_labels, data.processed_text, "edge_index"


def get_dataset(
    dataset: str,
    data_dir: str = "./data"
) -> Tuple[Any, np.ndarray, List[str], str]:
    """
    根据数据集名称自动选择合适的加载方式。
    
    Args:
        dataset: 数据集名称
        data_dir: 数据目录路径
        
    Returns:
        graph_data: 图结构数据 (邻接矩阵或边索引)
        labels: 异常标签
        texts: 节点文本列表
        data_type: 数据类型标识 ("adj_csr" 或 "edge_index")
    """
    dataset_lower = dataset.lower()
    
    if dataset_lower in ["cora", "wikics"]:
        return load_llmgnn_dataset(dataset, data_dir)
    else:
        adj, labels, texts = load_mat_dataset(dataset, data_dir)
        return adj, labels, texts, "adj_csr"