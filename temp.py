import numpy as np
import scipy.sparse as sp
import scipy.io as sio
import pandas as pd
import torch
import random
import os
import sys
from sklearn import metrics
from tqdm import tqdm
from collections import defaultdict
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc
from datasets import Dataset
from pygod.metric import eval_average_precision

# Transformers & PEFT
from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM, 
    BitsAndBytesConfig, 
    TrainingArguments
)
from peft import LoraConfig, PeftModel
from trl import SFTTrainer, DataCollatorForCompletionOnlyLM

# 尝试加载自定义 DataLoader
try:
    from raw_data_loader import LLMGNNDataLoader
except ImportError:
    LLMGNNDataLoader = None
import sys

# ==========================================
# 0. 全局配置
# ==========================================
MODEL_PATH = "Qwen/Qwen3-4B-Instruct-2507" # 建议升级到 Qwen2.5 (3B/7B) 效果更好且支持长文
DATA_NAME = "Citeseer"  # 可选: cora, citeseer, pubmed, History, wikics, etc.
if DATA_NAME == "cora":
    neighbors = 9
else:
    neighbors = 7
K_SHOTS = 64
 

SEED = 40
OUTPUT_DIR = f"./{DATA_NAME}_{K_SHOTS}_{SEED}_gad_lora_output"

tiny_datasets = ["cora", "Citeseer", "Pubmed"]
if DATA_NAME in tiny_datasets:
    LEARNING_RATE = 1e-4
    NUM_TRAIN_EPOCHS = 5
else:
    LEARNING_RATE = 2e-4
    NUM_TRAIN_EPOCHS = 3
MAX_SEQ_LENGTH = 2048  # [优化] 提升上下文长度，防止截断
def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True

set_random_seed(SEED)

# ==========================================
# 1. 文本处理辅助函数 (Token 安全卫士)
# ==========================================
def safe_text_truncate(text, max_words=100):
    """
    [优化] 文本硬截断：防止单个节点文本过长挤占 Prompt 空间。
    简单的按空格 split 估算词数，效率高于 tokenizer。
    """
    if not isinstance(text, str):
        text = str(text)
    words = text.split()
    if len(words) > max_words:
        return " ".join(words[:max_words]) + "..."
    return text

def construct_safe_prompt(cfg, target_text, neighbor_texts, neighbor_limit=5):
    """
    [优化] 统一的 Prompt 构造函数，集成 Token 预算控制。
    """
    # 1. Target Node 预算: 150 词
    clean_target = safe_text_truncate(target_text, max_words=150)
    
    # 2. Neighbors 预算: 限制前5个，每个60词 (5 * 60 = 300 词)
    # 总输入控制在 500-600 词左右，加上 System Prompt 远小于 2048
    clean_neighbors = []
    for t in neighbor_texts[:neighbor_limit]:
        clean_neighbors.append(f"- {safe_text_truncate(t, max_words=60)}")
        
    neighbors_str = "\n".join(clean_neighbors) if clean_neighbors else "No neighbors."

    # 3. 组装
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

# ==========================================
# 2. Config 配置类
# ==========================================
class PromptConfig:
    ACADEMIC = {
        "role": "Academic Auditor",
        "entity_name": "Target Paper",
        "neighbor_desc": "Cited/Citing Papers",
        "attr_task": "Identify the main scientific topic. Check if the text is coherent academic writing.",
        "struct_task": "Analyze if the Target Paper belongs to the research field formed by the Neighbors.",
        "struct_example_pos": "'Deep Learning' <-> 'Computer Vision' is COMPATIBLE.",
        "struct_example_neg": "'Deep Learning' <-> 'Cooking' is INCOMPATIBLE."
    }

    @staticmethod
    def get_config(dataset_name):
        dataset_name = dataset_name.lower()
        return PromptConfig.ACADEMIC

# ==========================================
# 3. 数据加载与预处理
# ==========================================
def load_mat(dataset):
    print(f"Loading {dataset} from .mat files...")
    try:
        data = sio.loadmat(f"./data/{dataset}/{dataset}.mat")
    except FileNotFoundError:
        # Fallback for relative paths
        data = sio.loadmat(f"data/{dataset}/{dataset}.mat")
        
    try:
        text_df = pd.read_csv(f'./data/{dataset}/{dataset}.csv')
        text_list = text_df['text'].tolist()
    except:
        text_df = pd.read_csv(f'./data/{dataset}/{dataset}.csv', header=None)
        text_list = text_df[0].tolist()

    label = data['Label'] if ('Label' in data) else data['gnd']
    network = data['Network'] if ('Network' in data) else data['A']
    
    adj = sp.csr_matrix(network)
    ano_labels = np.squeeze(np.array(label))
    return adj, ano_labels, text_list

def get_dataset(dataname):
    if dataname == "cora" or dataname == "wikics":
        if LLMGNNDataLoader is None:
            raise ImportError("LLMGNNDataLoader not found.")
        loader = LLMGNNDataLoader(data_dir="data/raw")
        data = loader.load_dataset(dataname, is_map_label=False)
        return data.edge_index, data.anomaly_labels, data.processed_text, "edge_index"
    else:
        adj, labels, texts = load_mat(dataname)
        return adj, labels, texts, "adj_csr"

def preprocess_adj_list(adj_or_edge_index, data_type, num_nodes, DATA_NAME):
    """
    将图结构转换为邻接表。
    """
    print("Preprocessing Graph structure to Adjacency List...")
    adj_list = [[] for _ in range(num_nodes)]
    
    if data_type == "adj_csr":
        for i in range(num_nodes):
            start = adj_or_edge_index.indptr[i]
            end = adj_or_edge_index.indptr[i+1]
            indices = adj_or_edge_index.indices[start:end]
            # 限制邻居索引数量，文本截断在 construct_safe_prompt 处理
            adj_list[i] = [int(n) for n in indices[:neighbors]]      
    elif data_type == "edge_index":
        src, dst = adj_or_edge_index
        if isinstance(src, torch.Tensor): src = src.cpu().numpy()
        if isinstance(dst, torch.Tensor): dst = dst.cpu().numpy()
        
        temp_dict = defaultdict(list)
        for s, d in zip(src, dst):
            if len(temp_dict[s]) < neighbors:
                temp_dict[s].append(int(d))
        
        for i in range(num_nodes):
            adj_list[i] = temp_dict[i]
            
    return adj_list

# ==========================================
# 4. 训练数据构造 (K-Shot)
# ==========================================
def prepare_cot_dataset_k_shot(adj_list, texts, labels, dataset_name, k_shots=32):
    cfg = PromptConfig.get_config(dataset_name)
    num_nodes = len(texts)
    indices = np.arange(num_nodes)
    
    all_anom_idx = indices[labels == 1]
    all_norm_idx = indices[labels == 0]
    
    # 启发式清洗：字数太少的视为噪声
    clean_anom_idx = [i for i in all_anom_idx if len(str(texts[i]).split()) > 5]
    
    # 确保训练集不占满所有异常样本 (保留至少50%给测试)
    max_allowable = int(len(clean_anom_idx) * 0.5) 
    real_k = min(k_shots, max_allowable) 
    
    if real_k < k_shots:
        print(f"Warning: Requested {k_shots} shots, but reducing to {real_k} to preserve test set.")

    # 采样
    train_anom_idx = np.random.choice(clean_anom_idx, real_k, replace=False)
    train_norm_idx = np.random.choice(all_norm_idx, real_k, replace=False)
    train_indices = np.concatenate([train_anom_idx, train_norm_idx])
    np.random.shuffle(train_indices)
    
    data_list = []
    
    for idx in train_indices:
        target_text = texts[idx]
        neighbor_indices = adj_list[idx]
        neighbor_texts = [texts[n] for n in neighbor_indices]
        
        # [优化] 使用统一的 Safe Prompt 构造器
        prompt = construct_safe_prompt(cfg, target_text, neighbor_texts, neighbor_limit=neighbors)

        # Status 放在最前，利于 next-token prediction
        if labels[idx] == 1:
            completion = " Risk. Analysis: The Target Paper's topic is strictly mismatched with the Neighbors' dominant field."
        else:
            completion = " Normal. Analysis: The Target Paper's research field is consistent and compatible with the Neighbors."
 
        data_list.append({"prompt": prompt, "completion": completion})
        
    print(f"Clean Dataset Constructed: {len(data_list)} samples.")
    return Dataset.from_list(data_list), train_indices

# ==========================================
# 5. LoRA 微调
# ==========================================
def fine_tune_model(train_dataset):
    print("Initializing Model for Fine-tuning...")
    
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )
    
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token 
    
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True
    )
    
    peft_config = LoraConfig(
        r=32, 
        lora_alpha=64,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.01,
        bias="none",
        task_type="CAUSAL_LM"
    )
    
    collator = DataCollatorForCompletionOnlyLM("Answer: Status:", tokenizer=tokenizer)
    
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=2, 
        gradient_accumulation_steps=4,
        num_train_epochs=NUM_TRAIN_EPOCHS,
        learning_rate=LEARNING_RATE,
        logging_steps=10,
        fp16=True,
        save_strategy="no",
        report_to="none"
    )
    
    trainer = SFTTrainer(
        model=model,
        train_dataset=train_dataset,
        peft_config=peft_config,
        args=training_args,
        formatting_func=lambda x: [f"{p}{c}" for p, c in zip(x['prompt'], x['completion'])],
        data_collator=collator,
        max_seq_length=MAX_SEQ_LENGTH, # [优化] 提升到 2048
    )
    
    trainer.train()
    trainer.model.save_pretrained(OUTPUT_DIR)
    
    # 清理内存
    del model, trainer
    torch.cuda.empty_cache()
    print("Fine-tuning finished. Adapter saved.")

# ==========================================
# 6. 批量推理检测器 (优化版)
# ==========================================
class LLMHybridProbaDetector:
    def __init__(self, base_model_path, adapter_path):
        print("Loading Hybrid Detector...")
        self.tokenizer = AutoTokenizer.from_pretrained(base_model_path, trust_remote_code=True)
        self.tokenizer.padding_side = 'left' # [关键] 推理必须左对齐
        self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Base Model
        self.base_model = AutoModelForCausalLM.from_pretrained(
            base_model_path, 
            device_map="auto", 
            torch_dtype=torch.float16, 
            trust_remote_code=True
        )
        
        # Load Adapter
        self.model = PeftModel.from_pretrained(self.base_model, adapter_path)
        self.model.eval()
        
        # 获取 Token IDs (注意前导空格)
        self.token_anomaly_id = self.tokenizer.encode(" Risk", add_special_tokens=False)
        self.token_normal_id = self.tokenizer.encode(" Normal", add_special_tokens=False)
        
        # 取最后一个 Token ID
        self.risk_token = self.token_anomaly_id[-1]
        self.norm_token = self.token_normal_id[-1]

    def batch_inference(self, prompts, use_adapter=False, batch_size=8):
        scores = []
        from contextlib import nullcontext
        ctx = self.model.disable_adapter() if not use_adapter else nullcontext()
        desc = "Inference (LoRA)" if use_adapter else "Inference (Base)"
        
        with ctx:
            for i in tqdm(range(0, len(prompts), batch_size), desc=desc):
                batch_prompts = prompts[i:i+batch_size]
                
                inputs = self.tokenizer(
                    batch_prompts, 
                    return_tensors="pt", 
                    padding=True, 
                    truncation=True, # [优化] 开启截断
                    max_length=MAX_SEQ_LENGTH # [优化] 与训练保持一致 2048
                ).to(self.model.device)
                
                with torch.no_grad():
                    outputs = self.model(**inputs)
                    logits = outputs.logits[:, -1, :]
                    
                    s_norm = logits[:, self.norm_token]
                    s_ano = logits[:, self.risk_token]
                    
                    token_logits = torch.stack([s_norm, s_ano], dim=1)
                    token_probs = torch.softmax(token_logits, dim=1)
                    batch_scores = token_probs[:, 1].cpu().tolist() # 取 Anomaly 概率

                    scores.extend(batch_scores)
        return scores

    def run_detection(self, texts, adj_list, labels, save_path, train_indices_set, dataset_name):
        cfg = PromptConfig.get_config(dataset_name)
        
        # 1. Attribute Prompts (Stream A)
        print(f"Constructing Attribute Prompts...")
        attr_prompts = []
        for text in texts:
            # 属性流只看单点，可以多给点长度
            clean_text = safe_text_truncate(text, max_words=300) 
            p = f"""Task: {cfg['attr_task']}
Text: "{clean_text}"
Step 1: Identify the main content.
Step 2: Check if the text is completely unrelated to the domain or contains noise.
Constraint:
- If the text is coherent and relevant, the status is 'Normal'.
- If the text contains obviously unrelated injected text or is nonsensical, the status is 'Risk'.
Answer: Status:"""
            attr_prompts.append(p)

        # 2. Structural Prompts (Stream B)
        print("Constructing Structural Prompts...")
        struct_prompts = []
        for idx, text in enumerate(texts):
            neighbor_indices = adj_list[idx]
            neighbor_texts = [texts[n] for n in neighbor_indices]
            
            # [优化] 使用完全一致的 Safe Prompt 构造器
            p = construct_safe_prompt(cfg, text, neighbor_texts, neighbor_limit=neighbors)
            struct_prompts.append(p)

        # 3. Base Model Inference (Stream A)
        attr_scores = self.batch_inference(attr_prompts, use_adapter=False, batch_size=8)
        
        # 4. LoRA Model Inference (Stream B)
        struct_scores = self.batch_inference(struct_prompts, use_adapter=True, batch_size=8)
        
        # 5. Fusion & Save
        final_scores = []
        if SEED == 40:
            with open(save_path, "w", encoding="utf-8") as f_out:
                f_out.write("NodeID,Label,FinalScore,AttrScore,StructScore,Split\n")
                
                for i in range(len(texts)):
                    # 简单求和融合 (也可以改为 Max)
                    final_score = attr_scores[i] + struct_scores[i]
                    
                    split_name = "Train" if i in train_indices_set else "Test"
                    f_out.write(f"{i},{labels[i]},{final_score:.6f},{attr_scores[i]:.6f},{struct_scores[i]:.6f},{split_name}\n")
                    final_scores.append(final_score)
        else:
            for i in range(len(texts)):
                final_score = attr_scores[i] + struct_scores[i]            
                final_scores.append(final_score)      

        return np.array(final_scores)

# ==========================================
# 7. 主程序入口
# ==========================================
if __name__ == "__main__":
    # 1. 准备数据
    adj_data, labels, texts, d_type = get_dataset(DATA_NAME)
    adj_list = preprocess_adj_list(adj_data, d_type, len(texts), DATA_NAME)
    
    # 2. 构造微调数据 (K-Shot)
    # 增大 K 值以获得更好的 LoRA 效果，前提是数据量允许
    train_ds, train_indices = prepare_cot_dataset_k_shot(adj_list, texts, labels, DATA_NAME, k_shots=K_SHOTS)
    train_indices_set = set(train_indices)
    # test_mask = [i for i in range(len(labels)) if i not in train_indices_set]
    # print(len(test_mask))
    # raise 
    # 3. 执行训练 (若无 Adapter)
    if not os.path.exists(OUTPUT_DIR):
        fine_tune_model(train_ds)
    else:
        print(f"Output directory {OUTPUT_DIR} exists, skipping training.")
    
    # 4. 执行推理
    detector = LLMHybridProbaDetector(MODEL_PATH, OUTPUT_DIR)
    result_file = f"{DATA_NAME}_{neighbors}_neighbor_finetuned_results.csv"
    
    all_scores = detector.run_detection(texts, adj_list, labels, result_file, train_indices_set, DATA_NAME)
    
    # 5. 评估指标 (仅 Test Set)
    test_mask = [i for i in range(len(labels)) if i not in train_indices_set]
    test_labels = labels[test_mask]
    test_scores = all_scores[test_mask]

    try:
        auroc = roc_auc_score(test_labels, test_scores)
        ap = eval_average_precision(test_labels, test_scores)
        precision, recall, _ = precision_recall_curve(test_labels, test_scores)
        auprc = auc(recall, precision)
        fpr, tpr, _ = metrics.roc_curve(test_labels, test_scores)

        print("\n" + "="*40)
        print(f"Final Results for {DATA_NAME} (Test Set Only)")
        print(f"Test Nodes: {len(test_labels)} / Total: {len(labels)}")
        print(f"ROC-AUC: {auroc:.4f}")
        print(f"AUPRC:   {auprc:.4f}")
        print(f"AP:      {ap:.4f}")
        print("="*40)
        
        with open("final_kshots_metrics.txt", "a") as f:
             f.write(f"{LEARNING_RATE},{NUM_TRAIN_EPOCHS}, {DATA_NAME}, {K_SHOTS}, AUC:{auroc:.4f}, AUPRC:{auprc:.4f}, AP:{ap:.4f}\n")
             
    except Exception as e:
        print(f"Metric calculation error: {e}")