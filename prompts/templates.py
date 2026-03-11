"""
Prompt 模板 - 提供结构化和属性检测的 Prompt 构造器
"""
from typing import List, Dict, Any
from utils.text_utils import safe_text_truncate, construct_neighbor_list
from prompts.config import PromptConfig


def construct_struct_prompt(
    cfg: Dict[str, Any],
    target_text: str,
    neighbor_texts: List[str],
    neighbor_limit: int = 5
) -> str:
    """
    构造结构化检测 Prompt（用于结构异常检测）。
    
    Args:
        cfg: Prompt 配置字典
        target_text: 目标节点文本
        neighbor_texts: 邻居节点文本列表
        neighbor_limit: 最大邻居数量
        
    Returns:
        完整的 Prompt 字符串
    """
    clean_target = safe_text_truncate(target_text, max_words=150)
    neighbors_str = construct_neighbor_list(
        neighbor_texts, 
        neighbor_limit=neighbor_limit,
        max_words_per_neighbor=60
    )
    
    prompt = f"""You are a strict {cfg['role']}.

{cfg['entity_name']}: "{clean_target}"

Neighbors ({cfg['neighbor_desc']}):
{neighbors_str}

Task: {cfg['struct_task']}

Step 1: Extract the specific category/topic of the {cfg['entity_name']}.
Step 2: Extract the dominant category/topic of the Neighbors.
Step 3: Compare them. Are they COMPATIBLE? 
    - {cfg['struct_example_pos']}
    - {cfg['struct_example_neg']}

Output format:
Analysis: [Brief reasoning]
Status: [Normal/Risk]

Answer: Status:"""
    
    return prompt


def construct_attr_prompt(
    cfg: Dict[str, Any],
    text: str,
    max_words: int = 300
) -> str:
    """
    构造属性检测 Prompt（用于属性异常检测）。
    
    Args:
        cfg: Prompt 配置字典
        text: 节点文本
        max_words: 最大词数限制
        
    Returns:
        完整的 Prompt 字符串
    """
    clean_text = safe_text_truncate(text, max_words=max_words)
    
    prompt = f"""Task: {cfg['attr_task']}
Text: "{clean_text}"
Step 1: Identify the main content.
Step 2: Check if the text is completely unrelated to the domain or contains noise.
Constraint:
- If the text is coherent and relevant, the status is 'Normal'.
- If the text contains obviously unrelated injected text or is nonsensical, the status is 'Risk'.
Answer: Status:"""
    
    return prompt