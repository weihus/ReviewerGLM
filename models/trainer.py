"""
模型训练模块 - LoRA 微调实现
"""
import os
import torch
from typing import Tuple, Any
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    TrainingArguments,
)
from peft import LoraConfig
from trl import SFTTrainer, DataCollatorForCompletionOnlyLM

from configs.default_config import ModelConfig, TrainingConfig


def create_bnb_config(model_cfg: ModelConfig) -> BitsAndBytesConfig:
    """创建 4bit 量化配置"""
    return BitsAndBytesConfig(
        load_in_4bit=model_cfg.load_in_4bit,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=getattr(torch, model_cfg.bnb_compute_dtype),
    )


def create_lora_config(model_cfg: ModelConfig) -> LoraConfig:
    """创建 LoRA 配置"""
    return LoraConfig(
        r=model_cfg.lora_r,
        lora_alpha=model_cfg.lora_alpha,
        target_modules=model_cfg.target_modules,
        lora_dropout=model_cfg.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
    )


def fine_tune_model(
    train_dataset: Dataset,
    model_cfg: ModelConfig,
    training_cfg: TrainingConfig,
    completion_marker: str = "Answer: Status:"
) -> None:
    """
    执行 LoRA 微调训练。
    
    Args:
        train_dataset: 训练数据集
        model_cfg: 模型配置
        training_cfg: 训练配置
        completion_marker: 完成标记符
    """
    print("Initializing Model for Fine-tuning...")
    
    # 量化配置
    bnb_config = create_bnb_config(model_cfg)
    
    # 加载 tokenizer 和模型
    tokenizer = AutoTokenizer.from_pretrained(
        model_cfg.model_path, 
        trust_remote_code=True
    )
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = 'right'
    
    model = AutoModelForCausalLM.from_pretrained(
        model_cfg.model_path,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    
    # LoRA 配置
    peft_config = create_lora_config(model_cfg)
    
    # 数据收集器
    collator = DataCollatorForCompletionOnlyLM(
        completion_marker, 
        tokenizer=tokenizer
    )
    
    # 训练参数
    training_args = TrainingArguments(
        output_dir=training_cfg.output_dir,
        per_device_train_batch_size=training_cfg.per_device_train_batch_size,
        gradient_accumulation_steps=training_cfg.gradient_accumulation_steps,
        num_train_epochs=training_cfg.num_train_epochs,
        learning_rate=training_cfg.learning_rate,
        logging_steps=training_cfg.logging_steps,
        fp16=training_cfg.fp16,
        save_strategy=training_cfg.save_strategy,
        report_to="none",
    )
    
    # 创建 Trainer
    trainer = SFTTrainer(
        model=model,
        train_dataset=train_dataset,
        peft_config=peft_config,
        args=training_args,
        formatting_func=lambda x: [
            f"{p}{c}" for p, c in zip(x['prompt'], x['completion'])
        ],
        data_collator=collator,
        max_seq_length=model_cfg.max_seq_length,
    )
    
    # 执行训练
    trainer.train()
    trainer.model.save_pretrained(training_cfg.output_dir)
    
    # 清理内存
    del model, trainer
    torch.cuda.empty_cache()
    
    print("Fine-tuning finished. Adapter saved.")