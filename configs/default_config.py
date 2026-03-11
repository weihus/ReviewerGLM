"""
默认配置文件 - 集中管理所有超参数和路径配置
"""
from dataclasses import dataclass, field
from typing import List, Dict, Optional


@dataclass
class ModelConfig:
    """模型相关配置"""
    model_path: str = "Qwen/Qwen3-4B-Instruct-2507"
    max_seq_length: int = 2048
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.01
    target_modules: List[str] = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj"
    ])
    load_in_4bit: bool = True
    bnb_compute_dtype: str = "float16"


@dataclass
class TrainingConfig:
    """训练相关配置"""
    output_dir: str = "./gad_lora_output"
    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 4
    num_train_epochs: int = 5
    learning_rate: float = 1e-4
    logging_steps: int = 10
    fp16: bool = True
    save_strategy: str = "no"


@dataclass
class DataConfig:
    """数据相关配置"""
    data_name: str = "Citeseer"
    k_shots: int = 64
    seed: int = 40
    neighbors: int = 7
    tiny_datasets: List[str] = field(default_factory=lambda: ["cora", "citeseer", "pubmed"])
    data_dir: str = "./data"


@dataclass
class InferenceConfig:
    """推理相关配置"""
    batch_size: int = 8
    use_adapter: bool = True


@dataclass
class GlobalConfig:
    """全局配置聚合"""
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    data: DataConfig = field(default_factory=DataConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    
    def __post_init__(self):
        """根据数据集自动调整配置"""
        data_name_lower = self.data.data_name.lower()
        
        # 根据数据集调整邻居数
        if data_name_lower == "cora":
            self.data.neighbors = 9
        else:
            self.data.neighbors = 7
        
        # 根据数据集调整学习率和 epochs
        if data_name_lower in [d.lower() for d in self.data.tiny_datasets]:
            self.training.learning_rate = 1e-4
            self.training.num_train_epochs = 5
        else:
            self.training.learning_rate = 2e-4
            self.training.num_train_epochs = 3
        
        # 设置输出目录
        self.training.output_dir = (
            f"./{self.data.data_name}_{self.data.k_shots}_"
            f"{self.data.seed}_gad_lora_output"
        )


def get_config() -> GlobalConfig:
    """获取全局配置实例"""
    return GlobalConfig()