# -*- coding: utf-8 -*-
# -*- author: Wayne.Yu -*-

""" export engine for intent classification """

import os
import sys
import argparse
from datetime import datetime

import torch
import torch.nn as nn
import torch.nn.functional as F
from loguru import logger
from transformers import BertTokenizer

from config import ArgsEngine, ArgsTrain
from convert2engine.onnx2engine import Onnx2Engine
from dataloader import IntentDataset
from modeling.intent import IntentModel
from utils import np_softmax


def convert2bert_input(text, tokenizer, max_length):
    model_inputs = tokenizer(
        text,
        max_length=max_length,
        padding="max_length",
        truncation=True,
        return_tensors="pt"
    )
    return model_inputs


# ✅ 包装类：在 forward 里自动加 softmax
class IntentModelWithSoftmax(nn.Module):
    def __init__(self, base_model):
        super().__init__()
        self.base = base_model

    def forward(self, input_ids, attention_mask):
        logits = self.base(input_ids, attention_mask)
        probs = F.softmax(logits, dim=-1)
        return probs


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("model_date", type=str, help="模型版本日期，例如 20231001")
    parser.add_argument("--with-softmax", action="store_true", help="是否导出带 softmax 的 ONNX")
    args = parser.parse_args()

    # ---- 参数设置 ----
    try:
        datetime.strptime(args.model_date, '%Y%m%d')
    except ValueError:
        logger.error("please input correct date format i.e `20231001`")
        sys.exit(1)

    model_date = args.model_date
    ArgsTrain.model_version = model_date
    ArgsTrain.data_path = os.path.join(ArgsTrain.root_path, f"data_file/{ArgsTrain.model_version}")
    ArgsTrain.save_path = os.path.join(ArgsTrain.root_path, f"data_file/{ArgsTrain.model_version}/weights")
    ArgsEngine.save_path = ArgsTrain.save_path
    
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    logger.info(f"正在准备导出模型，版本日期: {model_date}, 使用设备: {device}")

    # ---- 标签数量 ----
    label2id = IntentDataset.get_labels(ArgsTrain.data_path)
    num_labels = len(label2id)

    # ---- 模型加载 ----
    logger.info(f"加载权重文件: {os.path.join(ArgsTrain.save_path, ArgsTrain.pth_name)}")
    model = IntentModel(ArgsTrain.pretrained_model, num_labels, dropout=ArgsTrain.dropout)
    ckpt = torch.load(os.path.join(ArgsTrain.save_path, ArgsTrain.pth_name), map_location="cpu")
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()

    #  如果需要 softmax，就包装一下
    if args.with_softmax:
        model = IntentModelWithSoftmax(model)
        output_name = ["probability"]
    else:
        output_name = ["logits_intent"]

    # ---- 构造输入样例 ----
    sample_text = ["帮我查一下快递进度"]  # 随便给一个示例文本
    tokenizer = BertTokenizer.from_pretrained(ArgsTrain.pretrained_model)
    inputs_ = convert2bert_input(sample_text, tokenizer, ArgsTrain.max_length)
    inputs = {
        "input_ids": inputs_["input_ids"],
        "attention_mask": inputs_["attention_mask"]
    }
    del inputs_

    # ---- 导出 ONNX & Engine ----
    trans = Onnx2Engine(
        args=ArgsEngine,
        model=model,
        input_dict=inputs,
        output_names=output_name,
        device=device
    )
    out_torch, out_onnx, out_engine = trans(tensorrt_inference=False)

    # ---- 对比输出 ----
    if args.with_softmax:
        print(f"onnx_output(probability): {out_onnx[0]}")
    else:
        print(f"logits_torch: {out_torch[0]}")
        print(f"logits_onnx: {out_onnx[0]}")

