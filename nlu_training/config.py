# -*- coding: utf-8 -*-
# -*- author: Wayne.Yu -*-
import os
from dataclasses import dataclass

@dataclass
class ArgsTrain:
    # ------- 基础信息 -------
    model_version: str = "20260128"
    # 自动获取项目根目录 (即 d:\工作项目\intent_rec)
    root_path: str = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))             
    data_path: str = os.path.join(root_path, f"data_file/{model_version}")
    save_path: str = os.path.join(root_path, f"data_file/{model_version}/weights")        
    pth_name: str = "model.pth"

    # ------- 预训练模型 -------
    do_lower_case: bool = True
    pretrained_model: str = os.path.join(root_path, "pretrained_model/macbert_base_chinese")

    # ------- 数据/模型超参 -------
    max_length: int = 64
    dropout: float = 0.1

    # ------- 训练控制 -------
    do_train: bool = True
    do_eval: bool = False
    per_gpu_train_batch_size: int = 32
    per_gpu_eval_batch_size: int = 64
    num_train_epochs: int = 15
    patience: int = 3                       # 早停
    no_cuda: bool = False

    learning_rate: float = 5e-5
    warmup_proportion: float = 0.1
    adam_epsilon: float = 1e-6
    weight_decay: float = 0.01
    gradient_accumulation_steps: int = 1
    max_grad_norm: float = 1.0
    seed: int = 42
    fp16: bool = True                       # AMP
    max_steps: int = -1

    # ------- 日志/评估 -------
    print_step: int = 50
    eval_step: int = 1000                   

@dataclass
class ArgsEngine:
    pretrain_path = ArgsTrain.pretrained_model
    pth_name = ArgsTrain.pth_name
    onnx_name = "model.onnx"
    engine_name = "model.plan"
    save_path = ArgsTrain.save_path

    sequence_lengths = [ArgsTrain.max_length]

    fp16 = True
    builder = True
    verbose = False
    batch_sizes = [1, 2, 4, 8]
    max_batch_size = batch_sizes[-1]

# -


