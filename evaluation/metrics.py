"""
评估指标模块 - 计算异常检测性能指标
"""
import numpy as np
from typing import Tuple, Dict
from sklearn import metrics
from sklearn.metrics import (
    roc_auc_score, 
    precision_recall_curve, 
    auc,
)


def compute_detection_metrics(
    labels: np.ndarray, 
    scores: np.ndarray
) -> Dict[str, float]:
    """
    计算异常检测的综合评估指标。
    
    Args:
        labels: 真实标签数组
        scores: 预测分数数组
        
    Returns:
        包含各项指标的字典
    """
    auroc = roc_auc_score(labels, scores)
    
    precision, recall, _ = precision_recall_curve(labels, scores)
    auprc = auc(recall, precision)
    
    # 使用 pygod 或自定义的 AP 计算
    try:
        from pygod.metric import eval_average_precision
        ap = eval_average_precision(labels, scores)
    except ImportError:
        # Fallback: 使用 sklearn 的 average_precision_score
        from sklearn.metrics import average_precision_score
        ap = average_precision_score(labels, scores)
    
    fpr, tpr, _ = metrics.roc_curve(labels, scores)
    
    return {
        "auroc": auroc,
        "auprc": auprc,
        "ap": ap,
        "fpr": fpr.tolist(),
        "tpr": tpr.tolist(),
    }


def print_metrics(
    metrics_dict: Dict[str, float], 
    dataset_name: str,
    test_size: int,
    total_size: int
) -> None:
    """
    格式化打印评估结果。
    
    Args:
        metrics_dict: 指标字典
        dataset_name: 数据集名称
        test_size: 测试集大小
        total_size: 总样本数
    """
    print("\n" + "=" * 40)
    print(f"Final Results for {dataset_name} (Test Set Only)")
    print(f"Test Nodes: {test_size} / Total: {total_size}")
    print(f"ROC-AUC: {metrics_dict['auroc']:.4f}")
    print(f"AUPRC:   {metrics_dict['auprc']:.4f}")
    print(f"AP:      {metrics_dict['ap']:.4f}")
    print("=" * 40)


def save_metrics_to_file(
    metrics_dict: Dict[str, float],
    config_info: str,
    file_path: str = "final_kshots_metrics.txt"
) -> None:
    """
    将评估指标保存到文件。
    
    Args:
        metrics_dict: 指标字典
        config_info: 配置信息字符串
        file_path: 保存路径
    """
    log_line = (
        f"{config_info}, "
        f"AUC:{metrics_dict['auroc']:.4f}, "
        f"AUPRC:{metrics_dict['auprc']:.4f}, "
        f"AP:{metrics_dict['ap']:.4f}\n"
    )
    
    with open(file_path, "a", encoding="utf-8") as f:
        f.write(log_line)