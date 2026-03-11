#!/usr/bin/env python3
"""
单节点案例分析脚本 - 用于论文中的 Case Study

用法:
    # 分析单个节点
    python scripts/run_case_study.py --dataset cora --node-id 56
    
    # 分析多个节点（批量）
    python scripts/run_case_study.py --dataset cora --node-ids 56 123 789
    
    # 指定适配器路径
    python scripts/run_case_study.py --dataset cora --node-id 56 \
        --adapter-path ./cora_64_40_gad_lora_output
    
    # 保存输出到指定目录
    python scripts/run_case_study.py --dataset cora --node-id 56 \
        --output-dir ./outputs/my_case_studies
"""
import os
import sys
import argparse
from typing import List

# 添加项目根目录到路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

import numpy as np

from configs.default_config import get_config
from utils.seed import set_random_seed
from data.loader import get_dataset
from data.preprocessor import preprocess_adj_list
from models.case_study import AnomalyCaseStudy


def parse_args() -> argparse.Namespace:
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description="Run Case Study for Anomaly Detection",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    
    parser.add_argument(
        "--dataset", 
        type=str, 
        default="cora",
        choices=["cora", "citeseer", "pubmed", "wikics"],
        help="Dataset name (default: cora)"
    )
    
    parser.add_argument(
        "--node-id", 
        type=int, 
        default=None,
        help="Single node ID to analyze"
    )
    
    parser.add_argument(
        "--node-ids", 
        type=int, 
        nargs="+", 
        default=None,
        help="Multiple node IDs to analyze (batch mode)"
    )
    
    parser.add_argument(
        "--model-path", 
        type=str, 
        default="Qwen/Qwen3-4B-Instruct-2507",
        help="Base model path (default: Qwen/Qwen3-4B-Instruct-2507)"
    )
    
    parser.add_argument(
        "--adapter-path", 
        type=str, 
        default=None,
        help="LoRA adapter path (default: auto-generated based on dataset)"
    )
    
    parser.add_argument(
        "--seed", 
        type=int, 
        default=40,
        help="Random seed (default: 40)"
    )
    
    parser.add_argument(
        "--output-dir", 
        type=str, 
        default="./outputs/case_studies",
        help="Output directory for case study results"
    )
    
    parser.add_argument(
        "--neighbor-limit", 
        type=int, 
        default=None,
        help="Neighbor limit for structural analysis (default: auto based on dataset)"
    )
    
    parser.add_argument(
        "--no-save", 
        action="store_true",
        help="Do not save results to file"
    )
    
    return parser.parse_args()


def get_adapter_path(dataset: str, seed: int, adapter_path_arg: str = None) -> str:
    """
    获取或生成适配器路径。
    
    Args:
        dataset: 数据集名称
        seed: 随机种子
        adapter_path_arg: 命令行指定的适配器路径
        
    Returns:
        适配器路径
    """
    if adapter_path_arg:
        return adapter_path_arg
    
    # 根据数据集自动设置邻居数
    neighbor_count = 9 if dataset.lower() == "cora" else 7
    
    # 默认适配器路径格式
    adapter_path = f"./{dataset}_{neighbor_count}_{seed}_gad_lora_output"
    
    return adapter_path


def validate_node_id(node_id: int, labels: np.ndarray, dataset: str) -> bool:
    """
    验证节点 ID 是否合法。
    
    Args:
        node_id: 节点 ID
        labels: 标签数组
        dataset: 数据集名称
        
    Returns:
        是否合法
    """
    if node_id < 0 or node_id >= len(labels):
        print(f"Error: Node ID {node_id} out of range [0, {len(labels)-1}]")
        return False
    
    label_name = "Anomaly" if labels[node_id] == 1 else "Normal"
    print(f"Node {node_id} Ground Truth: {label_name}")
    
    return True


def main():
    """主函数"""
    args = parse_args()
    
    # 设置随机种子
    set_random_seed(args.seed)
    
    # 验证输入
    if args.node_id is None and args.node_ids is None:
        print("Error: Please specify --node-id or --node-ids")
        sys.exit(1)
    
    # 获取适配器路径
    adapter_path = get_adapter_path(args.dataset, args.seed, args.adapter_path)
    
    # 检查适配器是否存在
    if not os.path.exists(adapter_path):
        print(f"Error: Adapter path not found: {adapter_path}")
        print("Please run training first or specify correct --adapter-path")
        sys.exit(1)
    
    print("=" * 60)
    print("Case Study Configuration")
    print("=" * 60)
    print(f"Dataset: {args.dataset}")
    print(f"Model: {args.model_path}")
    print(f"Adapter: {adapter_path}")
    print(f"Seed: {args.seed}")
    print(f"Output Dir: {args.output_dir}")
    print("=" * 60)
    
    # 加载数据
    print("\nLoading dataset...")
    try:
        adj_data, labels, texts, d_type = get_dataset(args.dataset)
        
        # 设置邻居限制
        neighbor_limit = args.neighbor_limit
        if neighbor_limit is None:
            neighbor_limit = 9 if args.dataset.lower() == "cora" else 7
        
        adj_list = preprocess_adj_list(
            adj_data, 
            d_type, 
            len(texts), 
            neighbor_limit
        )
        
        print(f"Dataset loaded: {len(texts)} nodes")
        
    except Exception as e:
        print(f"Error loading dataset: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    # 确定要分析的节点 ID 列表
    if args.node_ids:
        node_ids = args.node_ids
        print(f"\nBatch mode: Analyzing {len(node_ids)} nodes")
    else:
        node_ids = [args.node_id]
        print(f"\nSingle mode: Analyzing node {args.node_id}")
    
    # 验证所有节点 ID
    for node_id in node_ids:
        if not validate_node_id(node_id, labels, args.dataset):
            sys.exit(1)
    
    # 初始化案例分析器
    print("\nInitializing Case Study Analyzer...")
    try:
        analyzer = AnomalyCaseStudy(
            base_model_path=args.model_path,
            adapter_path=adapter_path
        )
    except Exception as e:
        print(f"Error loading models: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    # 执行分析
    print("\nStarting Case Study Analysis...")
    try:
        if len(node_ids) == 1:
            # 单节点分析
            result = analyzer.explain_anomaly(
                node_id=node_ids[0],
                texts=texts,
                adj_list=adj_list,
                labels=labels,
                dataset_name=args.dataset,
                neighbor_limit=neighbor_limit,
                save_output=not args.no_save,
                output_dir=args.output_dir
            )
        else:
            # 批量分析
            results = analyzer.batch_case_studies(
                node_ids=node_ids,
                texts=texts,
                adj_list=adj_list,
                labels=labels,
                dataset_name=args.dataset,
                output_dir=args.output_dir
            )
            print(f"\nCompleted {len(results)} case studies")
        
        print("\n" + "=" * 60)
        print("Case Study Completed Successfully!")
        print("=" * 60)
        
    except Exception as e:
        print(f"Error during analysis: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()