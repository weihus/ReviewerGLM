"""
主程序入口 - 训练和评估流程
"""
import os
import sys
from typing import Set

# 添加项目根目录到路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from datasets import Dataset
import numpy as np

from configs.default_config import get_config, GlobalConfig
from utils.seed import set_random_seed
from data.loader import get_dataset
from data.preprocessor import preprocess_adj_list
from prompts.config import PromptConfig
from models.trainer import fine_tune_model
from models.detector import LLMHybridProbaDetector
from evaluation.metrics import compute_detection_metrics, print_metrics, save_metrics_to_file


def prepare_cot_dataset_k_shot(
    adj_list,
    texts,
    labels,
    dataset_name,
    k_shots: int = 32,
    seed: int = 40
) -> tuple:
    """准备 K-Shot 微调数据集"""
    cfg = PromptConfig.get_config(dataset_name)
    num_nodes = len(texts)
    indices = np.arange(num_nodes)
    
    # 设置随机种子
    np.random.seed(seed)
    
    all_anom_idx = indices[labels == 1]
    all_norm_idx = indices[labels == 0]
    
    # 启发式清洗
    clean_anom_idx = [
        i for i in all_anom_idx 
        if len(str(texts[i]).split()) > 5
    ]
    
    # 保留至少 50% 给测试
    max_allowable = int(len(clean_anom_idx) * 0.5)
    real_k = min(k_shots, max_allowable)
    
    if real_k < k_shots:
        print(f"Warning: Requested {k_shots} shots, reducing to {real_k}")
    
    # 采样
    train_anom_idx = np.random.choice(clean_anom_idx, real_k, replace=False)
    train_norm_idx = np.random.choice(all_norm_idx, real_k, replace=False)
    train_indices = np.concatenate([train_anom_idx, train_norm_idx])
    np.random.shuffle(train_indices)
    
    # 构造数据集
    data_list = []
    for idx in train_indices:
        target_text = texts[idx]
        neighbor_indices = adj_list[idx]
        neighbor_texts = [texts[n] for n in neighbor_indices]
        
        from prompts.templates import construct_struct_prompt
        prompt = construct_struct_prompt(cfg, target_text, neighbor_texts)
        
        if labels[idx] == 1:
            completion = " Risk. Analysis: The Target Paper's topic is strictly mismatched."
        else:
            completion = " Normal. Analysis: The Target Paper's field is consistent."
        
        data_list.append({"prompt": prompt, "completion": completion})
    
    print(f"Clean Dataset Constructed: {len(data_list)} samples.")
    return Dataset.from_list(data_list), train_indices


def main():
    """主函数"""
    # 1. 加载配置
    cfg = get_config()
    
    # 2. 设置随机种子
    set_random_seed(cfg.data.seed)
    
    # 3. 准备数据
    print(f"Loading dataset: {cfg.data.data_name}")
    adj_data, labels, texts, d_type = get_dataset(
        cfg.data.data_name, 
        cfg.data.data_dir
    )
    
    adj_list = preprocess_adj_list(
        adj_data, 
        d_type, 
        len(texts), 
        cfg.data.neighbors
    )
    
    # 4. 构造微调数据
    train_ds, train_indices = prepare_cot_dataset_k_shot(
        adj_list, 
        texts, 
        labels, 
        cfg.data.data_name,
        k_shots=cfg.data.k_shots,
        seed=cfg.data.seed
    )
    train_indices_set: Set[int] = set(train_indices)
    
    # 5. 执行训练
    if not os.path.exists(cfg.training.output_dir):
        fine_tune_model(train_ds, cfg.model, cfg.training)
    else:
        print(f"Output directory exists, skipping training.")
    
    # 6. 执行推理
    detector = LLMHybridProbaDetector(
        cfg.model.model_path, 
        cfg.training.output_dir,
        max_seq_length=cfg.model.max_seq_length
    )
    
    result_file = f"{cfg.data.data_name}_{cfg.data.neighbors}_results.csv"
    all_scores = detector.run_detection(
        texts, 
        adj_list, 
        labels, 
        result_file, 
        train_indices_set,
        cfg.data.data_name,
        cfg.data.neighbors
    )
    
    # 7. 评估指标 (仅测试集)
    test_mask = [i for i in range(len(labels)) if i not in train_indices_set]
    test_labels = labels[test_mask]
    test_scores = all_scores[test_mask]
    
    try:
        metrics_dict = compute_detection_metrics(test_labels, test_scores)
        print_metrics(
            metrics_dict, 
            cfg.data.data_name,
            len(test_labels), 
            len(labels)
        )
        
        config_info = (
            f"{cfg.training.learning_rate},{cfg.training.num_train_epochs}, "
            f"{cfg.data.data_name}, {cfg.data.k_shots}"
        )
        save_metrics_to_file(metrics_dict, config_info)
        
    except Exception as e:
        print(f"Metric calculation error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()