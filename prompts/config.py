"""
Prompt 配置管理 - 定义不同场景的 Prompt 模板
"""
from typing import Dict, Any


class PromptConfig:
    """Prompt 配置类 - 管理不同数据集的 Prompt 模板"""
    
    ACADEMIC: Dict[str, str] = {
        "role": "Academic Auditor",
        "entity_name": "Target Paper",
        "neighbor_desc": "Cited/Citing Papers",
        "attr_task": (
            "Identify the main scientific topic. "
            "Check if the text is coherent academic writing."
        ),
        "struct_task": (
            "Analyze if the Target Paper belongs to the research field "
            "formed by the Neighbors."
        ),
        "struct_example_pos": "'Deep Learning' <-> 'Computer Vision' is COMPATIBLE.",
        "struct_example_neg": "'Deep Learning' <-> 'Cooking' is INCOMPATIBLE."
    }
    
    GENERAL: Dict[str, str] = {
        "role": "Anomaly Detector",
        "entity_name": "Target Node",
        "neighbor_desc": "Connected Nodes",
        "attr_task": "Identify the main content and check for coherence.",
        "struct_task": "Analyze if the Target Node is consistent with Neighbors.",
        "struct_example_pos": "Similar topics are COMPATIBLE.",
        "struct_example_neg": "Different topics are INCOMPATIBLE."
    }
    
    @classmethod
    def get_config(cls, dataset_name: str) -> Dict[str, str]:
        """
        根据数据集名称获取对应的 Prompt 配置。
        
        Args:
            dataset_name: 数据集名称
            
        Returns:
            Prompt 配置字典
        """
        dataset_name_lower = dataset_name.lower()
        # 目前所有数据集使用学术配置，可扩展其他类型
        return cls.ACADEMIC