# -*- coding: utf-8 -*-
# -*- author: Wayne.Yu -*-

import os
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from loguru import logger
from typing import List, Union, Dict
from torch.utils.data import DataLoader, SequentialSampler
from transformers import BertTokenizer

from config import ArgsTrain
from modeling.intent import IntentModel
from dataloader import IntentDataset

class IntentPredictor:
    """
    意图识别推理器资产：封装了模型加载、预处理及单条/批量预测逻辑
    """
    def __init__(self, args: ArgsTrain = None):
        self.args = args if args else ArgsTrain()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # 1. 加载 Label 映射
        self.label2id = IntentDataset.get_labels(self.args.data_path)
        self.id2label = {i: l for l, i in self.label2id.items()}
        
        # 2. 初始化 Tokenizer
        self.tokenizer = BertTokenizer.from_pretrained(
            self.args.pretrained_model, 
            do_lower_case=self.args.do_lower_case
        )
        
        # 3. 加载模型
        self.model = IntentModel(
            self.args.pretrained_model, 
            num_labels=len(self.label2id), 
            dropout=self.args.dropout
        )
        ckpt_path = os.path.join(self.args.save_path, self.args.pth_name)
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"未找到模型权重文件: {ckpt_path}")
            
        ckpt = torch.load(ckpt_path, map_location=self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()
        logger.info(f"成功从 {ckpt_path} 加载模型权重")

    @torch.no_grad()
    def predict_single(self, text: str, top_k: int = 3) -> Dict:
        """
        单条预测逻辑：支持 CLI 快速测试
        """
        enc = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.args.max_length,
            return_tensors="pt"
        )
        enc = {k: v.to(self.device) for k, v in enc.items()}
        
        logits = self.model(**enc)
        probs = torch.nn.Softmax(dim=-1)(logits).cpu().numpy()[0]
        
        # 获取 Top-K
        top_indices = np.argsort(probs)[-top_k:][::-1]
        
        results = {
            "query": text,
            "top_predictions": [
                {
                    "label": self.id2label[i],
                    "prob": round(float(probs[i]), 4)
                } for i in top_indices
            ]
        }
        return results

    @torch.no_grad()
    def predict_batch(self, csv_path: str, output_path: str = None):
        """
        批量预测逻辑：使用 DataLoader 发挥 GPU 性能
        """
        # 复用 IntentDataset 的逻辑，即使没有 Label 也能跑（mode="test"）
        test_dataset = IntentDataset(self.args, self.tokenizer, self.label2id, mode="dev") 
        # 注意：这里临时借用 dev 模式，实际工业代码中建议定义专门的 test 逻辑
        
        dataloader = DataLoader(
            test_dataset,
            sampler=SequentialSampler(test_dataset),
            batch_size=self.args.per_gpu_eval_batch_size,
            collate_fn=IntentDataset.collate_fn,
            num_workers=4,
            pin_memory=True
        )
        
        all_results = []
        logger.info(f"开启批量推理模式，文件路径: {csv_path}")
        
        for batch in tqdm(dataloader, desc="Batch Inference"):
            input_ids, attention_mask, labels = [x.to(self.device) for x in batch]
            logits = self.model(input_ids=input_ids, attention_mask=attention_mask)
            probs = torch.nn.Softmax(dim=-1)(logits).cpu().numpy()
            
            for i, p in enumerate(probs):
                pred_id = int(np.argmax(p))
                all_results.append({
                    "pred_label": self.id2label[pred_id],
                    "confidence": round(float(p[pred_id]), 4)
                })
        
        # 读取原文件并拼装结果
        df_orig = pd.read_csv(os.path.join(self.args.data_path, "test.csv"))
        if len(df_orig) != len(all_results):
            logger.warning("原文件行数与预测结果行数不匹配，请检查数据加载逻辑！")
        
        df_res = pd.concat([df_orig, pd.DataFrame(all_results)], axis=1)
        
        if output_path:
            df_res.to_csv(output_path, index=False, encoding="utf-8-sig")
            logger.info(f"推理完成，结果已保存至: {output_path}")
        
        return df_res

def main():
    import argparse
    parser = argparse.ArgumentParser(description="意图识别预测工具")
    parser.add_argument("--text", type=str, help="单条测试文本")
    parser.add_argument("--batch", action="store_true", help="是否启动批量测试模式 (读取 test.csv)")
    parser.add_argument("--top_k", type=int, default=3, help="展示前 K 个可能意图")
    args_cli = parser.parse_args()

    predictor = IntentPredictor()

    if args_cli.text:
        res = predictor.predict_single(args_cli.text, top_k=args_cli.top_k)
        print("\n" + "="*20 + " 预测结果 " + "="*20)
        print(f"输入文本: {res['query']}")
        for i, item in enumerate(res['top_predictions']):
            print(f"Top-{i+1}: {item['label']} (概率: {item['prob']})")
        print("="*48 + "\n")

    if args_cli.batch:
        args_train = ArgsTrain()
        output_file = os.path.join(args_train.save_path, "batch_inference_results.csv")
        df_res = predictor.predict_batch(args_train.data_path, output_path=output_file)
        
        # 统计不同阈值下的表现
        if "intent_name" in df_res.columns:
            print("\n" + "="*20 + " 生产级阈值评估报表 " + "="*20)
            print(f"{'阈值 (Threshold)':<18} | {'全局 Acc':<12} | {'局部 Precision':<12} | {'覆盖率':<12}")
            print("-" * 75)
            
            y_true = df_res["intent_name"].values
            y_pred = df_res["pred_label"].values
            confidences = df_res["confidence"].values
            
            for th in [0.0, 0.8, 0.85]:
                mask = confidences >= th
                
                # 用户建议的：全局准确率 (分母始终是全部样本，拒绝也算错)
                correct_and_above = np.sum((confidences >= th) & (y_true == y_pred))
                global_acc = correct_and_above / len(y_true)
                
                # 覆盖率
                coverage = np.sum(mask) / len(y_true)
                
                # 局部准度 (Precision): 只有接受了的里面，算对的比例
                precision = correct_and_above / np.sum(mask) if np.sum(mask) > 0 else 0
                
                th_str = "无 (None)" if th == 0 else f">= {th}"
                print(f"{th_str:<18} | {global_acc:.4f}{' ':<8} | {precision:.4f}{' ':<10} | {coverage:.2%} ")
            
            print("\n注：[全局 Acc] 代表全量样本的成功率(拒绝计为错); [局部 Precision] 代表机器人敢回答时的准确率。")
            print("="*48 + "\n")

if __name__ == "__main__":
    main()
