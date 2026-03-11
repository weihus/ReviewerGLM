"""
文本处理工具函数 - 提供安全的文本截断和预处理功能
"""
from typing import List, Optional


def safe_text_truncate(text: str, max_words: int = 100) -> str:
    """
    安全截断文本，防止单个节点文本过长。
    
    Args:
        text: 输入文本
        max_words: 最大词数限制
        
    Returns:
        截断后的文本
    """
    if not isinstance(text, str):
        text = str(text)
    
    words = text.split()
    if len(words) > max_words:
        return " ".join(words[:max_words]) + "..."
    return text


def construct_neighbor_list(
    neighbor_texts: List[str], 
    neighbor_limit: int = 5,
    max_words_per_neighbor: int = 60
) -> str:
    """
    构造格式化的邻居文本列表。
    
    Args:
        neighbor_texts: 邻居节点文本列表
        neighbor_limit: 最大邻居数量
        max_words_per_neighbor: 每个邻居的最大词数
        
    Returns:
        格式化的邻居文本字符串
    """
    clean_neighbors = []
    for t in neighbor_texts[:neighbor_limit]:
        truncated = safe_text_truncate(t, max_words=max_words_per_neighbor)
        clean_neighbors.append(f"- {truncated}")
    
    return "\n".join(clean_neighbors) if clean_neighbors else "No neighbors."