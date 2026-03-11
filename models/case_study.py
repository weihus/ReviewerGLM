"""
案例分析模块 - 用于论文中的单节点异常解释和可视化
"""
import os
import torch
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM, 
    BitsAndBytesConfig
)
from peft import PeftModel

from configs.default_config import ModelConfig
from prompts.config import PromptConfig
from prompts.templates import construct_struct_prompt, construct_attr_prompt
from utils.text_utils import safe_text_truncate


@dataclass
class CaseStudyResult:
    """案例分析结果数据类"""
    node_id: int
    dataset_name: str
    ground_truth: str
    attribute_explanation: str
    structural_explanation: str
    target_text: str
    neighbors_str: str
    neighbor_count: int


class AnomalyCaseStudy:
    """
    异常案例分析器 - 提供单节点的详细异常解释。
    
    适用于论文中的 Case Study，展示模型如何从属性和结构
    两个维度解释节点的异常性。
    """
    
    def __init__(
        self, 
        base_model_path: str, 
        adapter_path: str,
        max_seq_length: int = 2048
    ):
        """
        初始化案例分析器。
        
        Args:
            base_model_path: 基础模型路径
            adapter_path: LoRA 适配器路径
            max_seq_length: 最大序列长度
        """
        print("=" * 60)
        print("Loading Models for Case Study...")
        print("=" * 60)
        
        self.max_seq_length = max_seq_length
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # 加载 Tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            base_model_path, 
            trust_remote_code=True
        )
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = 'left'
        
        # 4bit 量化配置（与训练保持一致）
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
        )
        
        # 加载基础模型
        self.base_model = AutoModelForCausalLM.from_pretrained(
            base_model_path,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
        )
        
        # 加载 LoRA 适配器
        self.lora_model = PeftModel.from_pretrained(
            self.base_model, 
            adapter_path, 
            adapter_name="struct_adapter"
        )
        self.lora_model.eval()
        
        print("Models Loaded Successfully!")
        print("=" * 60)
    
    def _generate_explanation(
        self, 
        prompt: str, 
        explanation_type: str = "attribute",
        temperature: float = 0.1,
        max_new_tokens: int = 300
    ) -> str:
        """
        生成异常解释文本。
        
        Args:
            prompt: 输入 Prompt
            explanation_type: 解释类型 ("attribute" 或 "structural")
            temperature: 采样温度
            max_new_tokens: 最大生成 token 数
            
        Returns:
            生成的解释文本
        """
        # 根据解释类型调整 Prompt 和参数
        if explanation_type == "attribute":
            refined_prompt = prompt
            max_tokens = min(max_new_tokens, 300)
        else:  # structural
            # 结构分析需要更详细的比较
            refined_prompt = prompt.replace(
                "Answer: Status:", 
                "Detailed Comparison Analysis:"
            )
            max_tokens = min(max_new_tokens, 150)
        
        # Tokenize
        inputs = self.tokenizer(
            refined_prompt, 
            return_tensors="pt"
        ).to(self.lora_model.device)
        
        # 生成
        with torch.no_grad():
            outputs = self.lora_model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                temperature=temperature,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id,
                top_p=0.9,
                repetition_penalty=1.1,
            )
        
        # 解码并提取生成部分
        full_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        generated_text = full_text[len(refined_prompt):].strip()
        
        return generated_text
    
    def explain_anomaly(
        self,
        node_id: int,
        texts: List[str],
        adj_list: List[List[int]],
        labels: np.ndarray,
        dataset_name: str,
        neighbor_limit: Optional[int] = None,
        save_output: bool = True,
        output_dir: str = "./outputs/case_studies"
    ) -> CaseStudyResult:
        """
        对指定节点进行详细的异常解释分析。
        
        Args:
            node_id: 目标节点 ID
            texts: 所有节点文本列表
            adj_list: 邻接表
            labels: 真实标签数组
            dataset_name: 数据集名称
            neighbor_limit: 邻居数量限制（默认根据数据集自动设置）
            save_output: 是否保存输出到文件
            output_dir: 输出目录
            
        Returns:
            CaseStudyResult 数据类实例
        """
        cfg = PromptConfig.get_config(dataset_name)
        
        # 获取目标节点信息
        target_text = texts[node_id]
        neighbor_indices = adj_list[node_id]
        neighbor_texts = [texts[n] for n in neighbor_indices]
        
        # 设置邻居限制
        if neighbor_limit is None:
            neighbor_limit = 9 if dataset_name.lower() == "cora" else 7
        
        # 确定真实标签
        ground_truth = "Anomaly (Risk)" if labels[node_id] == 1 else "Normal"
        
        print("\n" + "=" * 80)
        print(f"🌟 CASE STUDY: NODE {node_id}")
        print(f"   Dataset: {dataset_name}")
        print(f"   Ground Truth: {ground_truth}")
        print("=" * 80)
        
        # ==========================================
        # 流 A: 属性异常解释 (使用 Base 模型)
        # ==========================================
        attr_prompt = construct_attr_prompt(cfg, target_text, max_words=300)
        
        print("\n[Running Attribute Analysis (Base Model)...]")
        with self.lora_model.disable_adapter():
            attr_explanation = self._generate_explanation(
                attr_prompt, 
                explanation_type="attribute"
            )
        
        # ==========================================
        # 流 B: 结构异常解释 (使用 LoRA 模型)
        # ==========================================
        struct_prompt = construct_struct_prompt(
            cfg, 
            target_text, 
            neighbor_texts, 
            neighbor_limit=neighbor_limit
        )
        
        # 提取邻居文本用于展示
        neighbors_str = ""
        for i, nt in enumerate(neighbor_texts[:neighbor_limit]):
            neighbors_str += f"  Neighbor {i+1}: {safe_text_truncate(nt, max_words=40)}\n"
        
        print("[Running Structural Analysis (LoRA Model)...]")
        self.lora_model.set_adapter("struct_adapter")
        struct_explanation = self._generate_explanation(
            struct_prompt, 
            explanation_type="structural"
        )
        
        # ==========================================
        # 输出结果汇总
        # ==========================================
        print("\n" + "-" * 80)
        print(f"📄 [Target Text (Truncated)]:")
        print(f"   {safe_text_truncate(target_text, max_words=80)}")
        
        print(f"\n🔗 [Neighbors Context ({len(neighbor_indices)} connections)]:")
        print(neighbors_str)
        
        print("-" * 80)
        print(f"【Attribute Anomaly Explanation】(Base Model):")
        print(f">> {attr_explanation}")
        
        print(f"\n【Structural Anomaly Explanation】(LoRA Model):")
        print(f">> {struct_explanation}")
        print("=" * 80 + "\n")
        
        # 创建结果对象
        result = CaseStudyResult(
            node_id=node_id,
            dataset_name=dataset_name,
            ground_truth=ground_truth,
            attribute_explanation=attr_explanation,
            structural_explanation=struct_explanation,
            target_text=target_text,
            neighbors_str=neighbors_str,
            neighbor_count=len(neighbor_indices)
        )
        
        # 保存输出
        if save_output:
            self._save_result(result, output_dir)
        
        return result
    
    def _save_result(
        self, 
        result: CaseStudyResult, 
        output_dir: str = "./outputs/case_studies"
    ) -> str:
        """
        保存案例分析结果到文件。
        
        Args:
            result: 案例分析结果
            output_dir: 输出目录
            
        Returns:
            保存的文件路径
        """
        os.makedirs(output_dir, exist_ok=True)
        
        filename = (
            f"case_study_{result.dataset_name}_"
            f"node{result.node_id}.txt"
        )
        filepath = os.path.join(output_dir, filename)
        
        with open(filepath, "w", encoding="utf-8") as f:
            f.write("=" * 80 + "\n")
            f.write(f"CASE STUDY REPORT\n")
            f.write("=" * 80 + "\n\n")
            
            f.write(f"Node ID: {result.node_id}\n")
            f.write(f"Dataset: {result.dataset_name}\n")
            f.write(f"Ground Truth: {result.ground_truth}\n")
            f.write(f"Neighbor Count: {result.neighbor_count}\n\n")
            
            f.write("-" * 80 + "\n")
            f.write("TARGET TEXT:\n")
            f.write("-" * 80 + "\n")
            f.write(f"{result.target_text}\n\n")
            
            f.write("-" * 80 + "\n")
            f.write("NEIGHBORS CONTEXT:\n")
            f.write("-" * 80 + "\n")
            f.write(f"{result.neighbors_str}\n\n")
            
            f.write("-" * 80 + "\n")
            f.write("ATTRIBUTE ANOMALY EXPLANATION (Base Model):\n")
            f.write("-" * 80 + "\n")
            f.write(f"{result.attribute_explanation}\n\n")
            
            f.write("-" * 80 + "\n")
            f.write("STRUCTURAL ANOMALY EXPLANATION (LoRA Model):\n")
            f.write("-" * 80 + "\n")
            f.write(f"{result.structural_explanation}\n\n")
            
            f.write("=" * 80 + "\n")
        
        print(f"Case study saved to: {filepath}")
        return filepath
    
    def batch_case_studies(
        self,
        node_ids: List[int],
        texts: List[str],
        adj_list: List[List[int]],
        labels: np.ndarray,
        dataset_name: str,
        output_dir: str = "./outputs/case_studies"
    ) -> List[CaseStudyResult]:
        """
        批量执行多个节点的案例分析。
        
        Args:
            node_ids: 节点 ID 列表
            texts: 所有节点文本列表
            adj_list: 邻接表
            labels: 真实标签数组
            dataset_name: 数据集名称
            output_dir: 输出目录
            
        Returns:
            案例分析结果列表
        """
        results = []
        for node_id in node_ids:
            print(f"\n{'='*60}")
            print(f"Processing Node {node_id} ({node_ids.index(node_id)+1}/{len(node_ids)})")
            print(f"{'='*60}")
            
            result = self.explain_anomaly(
                node_id=node_id,
                texts=texts,
                adj_list=adj_list,
                labels=labels,
                dataset_name=dataset_name,
                save_output=True,
                output_dir=output_dir
            )
            results.append(result)
        
        # 保存汇总报告
        self._save_summary_report(results, output_dir)
        
        return results
    
    def _save_summary_report(
        self, 
        results: List[CaseStudyResult], 
        output_dir: str
    ) -> None:
        """保存批量案例分析的汇总报告"""
        summary_path = os.path.join(output_dir, "case_study_summary.md")
        
        with open(summary_path, "w", encoding="utf-8") as f:
            f.write("# Case Study Summary Report\n\n")
            f.write(f"**Total Nodes Analyzed:** {len(results)}\n\n")
            
            f.write("## Results Overview\n\n")
            f.write("| Node ID | Dataset | Ground Truth | Neighbors |\n")
            f.write("|---------|---------|--------------|-----------|\n")
            
            for r in results:
                f.write(
                    f"| {r.node_id} | {r.dataset_name} | "
                    f"{r.ground_truth} | {r.neighbor_count} |\n"
                )
            
            f.write("\n## Detailed Reports\n\n")
            for r in results:
                f.write(f"### Node {r.node_id}\n\n")
                f.write(f"- **Ground Truth:** {r.ground_truth}\n")
                f.write(f"- **Attribute Explanation:** {r.attribute_explanation[:200]}...\n")
                f.write(f"- **Structural Explanation:** {r.structural_explanation[:200]}...\n\n")
        
        print(f"Summary report saved to: {summary_path}")