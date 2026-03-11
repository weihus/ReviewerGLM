"""
数据预处理模块 - 图结构转换和邻接表构建
"""
from typing import List, Dict, Any
from collections import defaultdict
import numpy as np
import torch
import scipy.sparse as sp


def preprocess_adj_list(
    adj_or_edge_index: Any,
    data_type: str,
    num_nodes: int,
    max_neighbors: int = 7
) -> List[List[int]]:
    """
    将图结构转换为邻接表。
    
    Args:
        adj_or_edge_index: 图结构数据 (CSR 矩阵或边索引)
        data_type: 数据类型 ("adj_csr" 或 "edge_index")
        num_nodes: 节点数量
        max_neighbors: 每个节点的最大邻居数
        
    Returns:
        adj_list: 邻接表表示
    """
    print("Preprocessing Graph structure to Adjacency List...")
    adj_list: List[List[int]] = [[] for _ in range(num_nodes)]
    
    if data_type == "adj_csr":
        adj_csr: sp.csr_matrix = adj_or_edge_index
        for i in range(num_nodes):
            start = adj_csr.indptr[i]
            end = adj_csr.indptr[i + 1]
            indices = adj_csr.indices[start:end]
            adj_list[i] = [int(n) for n in indices[:max_neighbors]]
            
    elif data_type == "edge_index":
        src, dst = adj_or_edge_index
        if isinstance(src, torch.Tensor):
            src = src.cpu().numpy()
        if isinstance(dst, torch.Tensor):
            dst = dst.cpu().numpy()
        
        temp_dict: Dict[int, List[int]] = defaultdict(list)
        for s, d in zip(src, dst):
            if len(temp_dict[s]) < max_neighbors:
                temp_dict[s].append(int(d))
        
        for i in range(num_nodes):
            adj_list[i] = temp_dict.get(i, [])
    
    return adj_list