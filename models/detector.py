"""
推理检测模块 - 批量推理和异常分数计算
"""
import os
import torch
import numpy as np
from typing import List, Set, Tuple, Optional
from tqdm import tqdm
from contextlib import nullcontext
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

from configs.default_config import ModelConfig, InferenceConfig
from prompts.templates import construct_struct_prompt, construct_attr_prompt
from prompts.config import PromptConfig


class LLMHybridProbaDetector:
    """
    混合概率检测器 - 结合属性和结构信息进行异常检测。
    """
    
    def __init__(
        self, 
        base_model_path: str, 
        adapter_path: str,
        max_seq_length: int = 2048
    ):
        """
        初始化检测器。
        
        Args:
            base_model_path: 基础模型路径
            adapter_path: LoRA 适配器路径
            max_seq_length: 最大序列长度
        """
        print("Loading Hybrid Detector...")
        
        self.max_seq_length = max_seq_length
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # 加载 tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            base_model_path, 
            trust_remote_code=True
        )
        self.tokenizer.padding_side = 'left'
        self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # 加载基础模型
        self.base_model = AutoModelForCausalLM.from_pretrained(
            base_model_path,
            device_map="auto",
            torch_dtype=torch.float16,
            trust_remote_code=True,
        )
        
        # 加载 LoRA 适配器
        self.model = PeftModel.from_pretrained(self.base_model, adapter_path)
        self.model.eval()
        
        # 获取关键 Token IDs
        self._init_token_ids()
    
    def _init_token_ids(self) -> None:
        """初始化异常和正常状态的 Token IDs"""
        token_anomaly_id = self.tokenizer.encode(" Risk", add_special_tokens=False)
        token_normal_id = self.tokenizer.encode(" Normal", add_special_tokens=False)
        
        self.risk_token = token_anomaly_id[-1]
        self.norm_token = token_normal_id[-1]
    
    def batch_inference(
        self, 
        prompts: List[str], 
        use_adapter: bool = True,
        batch_size: int = 8
    ) -> List[float]:
        """
        批量推理获取异常分数。
        
        Args:
            prompts: Prompt 列表
            use_adapter: 是否使用 LoRA 适配器
            batch_size: 批处理大小
            
        Returns:
            异常概率分数列表
        """
        scores: List[float] = []
        ctx = self.model.disable_adapter() if not use_adapter else nullcontext()
        desc = "Inference (LoRA)" if use_adapter else "Inference (Base)"
        
        with ctx:
            for i in tqdm(range(0, len(prompts), batch_size), desc=desc):
                batch_prompts = prompts[i:i + batch_size]
                
                inputs = self.tokenizer(
                    batch_prompts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=self.max_seq_length,
                ).to(self.model.device)
                
                with torch.no_grad():
                    outputs = self.model(**inputs)
                    logits = outputs.logits[:, -1, :]
                    
                    s_norm = logits[:, self.norm_token]
                    s_ano = logits[:, self.risk_token]
                    
                    token_logits = torch.stack([s_norm, s_ano], dim=1)
                    token_probs = torch.softmax(token_logits, dim=1)
                    batch_scores = token_probs[:, 1].cpu().tolist()
                    
                    scores.extend(batch_scores)
        
        return scores
    
    def run_detection(
        self,
        texts: List[str],
        adj_list: List[List[int]],
        labels: np.ndarray,
        save_path: str,
        train_indices_set: Set[int],
        dataset_name: str,
        neighbor_limit: int = 7,
    ) -> np.ndarray:
        """
        执行完整的异常检测流程。
        
        Args:
            texts: 节点文本列表
            adj_list: 邻接表
            labels: 真实标签
            save_path: 结果保存路径
            train_indices_set: 训练集索引集合
            dataset_name: 数据集名称
            neighbor_limit: 邻居数量限制
            
        Returns:
            最终异常分数数组
        """
        cfg = PromptConfig.get_config(dataset_name)
        
        # 1. 构造属性 Prompts
        print("Constructing Attribute Prompts...")
        attr_prompts = [
            construct_attr_prompt(cfg, text) for text in texts
        ]
        
        # 2. 构造结构 Prompts
        print("Constructing Structural Prompts...")
        struct_prompts = []
        for idx, text in enumerate(texts):
            neighbor_indices = adj_list[idx]
            neighbor_texts = [texts[n] for n in neighbor_indices]
            p = construct_struct_prompt(cfg, text, neighbor_texts, neighbor_limit)
            struct_prompts.append(p)
        
        # 3. 基础模型推理 (属性流)
        attr_scores = self.batch_inference(attr_prompts, use_adapter=False)
        
        # 4. LoRA 模型推理 (结构流)
        struct_scores = self.batch_inference(struct_prompts, use_adapter=True)
        
        # 5. 融合分数并保存
        final_scores = []
        with open(save_path, "w", encoding="utf-8") as f_out:
            f_out.write("NodeID,Label,FinalScore,AttrScore,StructScore,Split\n")
            
            for i in range(len(texts)):
                final_score = attr_scores[i] + struct_scores[i]
                split_name = "Train" if i in train_indices_set else "Test"
                
                f_out.write(
                    f"{i},{labels[i]},{final_score:.6f},"
                    f"{attr_scores[i]:.6f},{struct_scores[i]:.6f},{split_name}\n"
                )
                final_scores.append(final_score)
        
        return np.array(final_scores)