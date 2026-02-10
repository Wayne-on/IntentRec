import os
import time
import torch
import requests
import numpy as np
import pandas as pd
from tqdm import tqdm
from typing import List, Dict, Any, Optional
from transformers import BertTokenizer

# 获取项目根目录 (假设脚本在 tests/ 目录下)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys_path = os.path.join(BASE_DIR, "nlu_training")
import sys
if sys_path not in sys.path:
    sys.path.append(sys_path)

from modeling.intent import IntentModel

# ================= 配置区 =================
# 注意：以下路径均相对于项目根目录
MODEL_VERSION = "20260128"
TEST_SET_PATH = os.path.join(BASE_DIR, "data_file", "20251105", "test.csv")
PTH_PATH = os.path.join(BASE_DIR, "data_file", MODEL_VERSION, "weights", "model.pth")
PRETRAINED_MODEL = os.path.join(BASE_DIR, "pretrained_model", "macbert_base_chinese")
TRAIN_DATA_PATH = os.path.join(BASE_DIR, "data_file", MODEL_VERSION, "train.csv")

# Dify 配置 (QA)
DIFY_API_URL = "https://alg-difyplatform.yunlu-tech.cn/v1/workflows/run"
DIFY_API_KEY = "app-9BA0Qf9pKxOFFkBC1b1HHLbK"

# 影子卫士 (Shadow Guard) 阈值
T_IN = 0.85          # SOP 进入阈值
T_CHECK = 0.75       # SOP 澄清阈值
T_SHADOW_H = 0.98    # Shadow 强纠偏阈值
T_SHADOW_L = 0.95    # Shadow 澄清区纠偏阈值

# 报表输出
REPORT_DIR = os.path.join(BASE_DIR, "tests")
TIMESTAMP = time.strftime("%Y%m%d_%H%M%S")
REPORT_PATH = os.path.join(REPORT_DIR, f"hybrid_eval_report_{TIMESTAMP}.csv")

# ================= 核心类 =================

class HybridEvaluator:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Loading BERT model to {self.device}...")
        
        # 1. 加载 Label 映射 (从训练集获取)
        if not os.path.exists(TRAIN_DATA_PATH):
            raise FileNotFoundError(f"训练集文件不存在: {TRAIN_DATA_PATH}")
            
        df_train = pd.read_csv(TRAIN_DATA_PATH, encoding='utf-8-sig')
        self.label_names = sorted(df_train['intent_name'].unique().tolist())
        self.label2id = {name: i for i, name in enumerate(self.label_names)}
        self.id2label = {i: name for name, i in self.label2id.items()}
        print(f"Total labels: {len(self.label_names)}")
        
        # SOP_CLASSES 为除了 "其他" 之外的所有意图
        self.sop_classes = [l for l in self.label_names if l != "其他"]
        
        # 2. 加载模型 & Tokenizer
        if not os.path.exists(PRETRAINED_MODEL):
            raise FileNotFoundError(f"预训练模型路径不存在: {PRETRAINED_MODEL}")
            
        self.tokenizer = BertTokenizer.from_pretrained(PRETRAINED_MODEL)
        self.model = IntentModel(PRETRAINED_MODEL, num_labels=len(self.label2id))
        
        if not os.path.exists(PTH_PATH):
            raise FileNotFoundError(f"模型权重文件不存在: {PTH_PATH}")
            
        ckpt = torch.load(PTH_PATH, map_location=self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()
        self.softmax = torch.nn.Softmax(dim=-1)

    @torch.no_grad()
    def call_bert(self, query: str):
        """调用本地 BERT 模型"""
        enc = self.tokenizer(
            query,
            truncation=True,
            padding="max_length",
            max_length=64, # 需与训练时保持一致
            return_tensors="pt"
        )
        enc = {k: v.to(self.device) for k, v in enc.items()}
        logits = self.model(**enc)
        probs = self.softmax(logits).cpu().numpy()[0]
        
        idx = np.argmax(probs)
        prob = probs[idx]
        intent = self.id2label[idx]
        return intent, float(prob), probs.tolist()

    def call_qa(self, query: str):
        """调用 Dify 向量检索接口"""
        payload = {
            "inputs": {"inputs": str(query)},
            "response_mode": "blocking",
            "user": "hybrid_eval_user",
        }
        headers = {
            "Authorization": f"Bearer {DIFY_API_KEY}",
            "Content-Type": "application/json",
        }
        try:
            resp = requests.post(DIFY_API_URL, json=payload, headers=headers, timeout=60)
            if resp.status_code == 200:
                outputs = resp.json().get("data", {}).get("outputs", {})
                return {
                    "intent": outputs.get("intent"),
                    "score": float(outputs.get("score", 0)),
                    "match_text": outputs.get("match_text", "")
                }
            else:
                print(f"Dify Error: HTTP {resp.status_code} - {resp.text}")
        except Exception as e:
            print(f"Dify Exception: {e}")
        return {"intent": "OTHER", "score": 0.0, "match_text": ""}

    def predict(self, query: str):
        """
        影子卫士逻辑 (Shadow Guard Logic)
        """
        # 并行获取结果
        bert_intent, bert_prob, bert_full_probs = self.call_bert(query)
        qa_res = self.call_qa(query)
        qa_intent, qa_score = qa_res["intent"], qa_res["score"]
        
        # 记录中间过程
        decision_path = ""
        final_intent = ""
        final_score = 0.0
        final_source = ""

        # 1. 影子强纠偏 (Shadow Override)
        if qa_score >= T_SHADOW_H:
            final_intent = qa_intent
            final_score = qa_score
            final_source = "QA (Shadow Override)"
            decision_path = "1. Shadow Override"

        # 2. SOP 流程执行
        elif bert_intent in self.sop_classes and bert_prob >= T_IN:
            final_intent = bert_intent
            final_score = bert_prob
            final_source = "BERT (SOP Execute)"
            decision_path = "2. SOP Execute"

        # 3. SOP 指令澄清
        elif bert_intent in self.sop_classes and T_CHECK <= bert_prob < T_IN:
            if qa_score >= T_SHADOW_L:
                final_intent = qa_intent
                final_score = qa_score
                final_source = "QA (Clarify Boost)"
                decision_path = "3. SOP Clarify -> QA Boost"
            else:
                final_intent = bert_intent
                final_score = bert_prob
                final_source = "BERT (SOP Clarify)"
                decision_path = "3. SOP Clarify -> BERT"

        # 4. 回落 QA 链路 (包括 BERT 命中 OTHER 或置信度过低)
        else:
            final_intent = qa_intent
            final_score = qa_score
            final_source = "QA (Fallback)"
            decision_path = "4. Fallback QA"

        return {
            "query": query,
            "pred_intent": final_intent,
            "pred_score": final_score,
            "source": final_source,
            "decision_path": decision_path,
            "bert_intent": bert_intent,
            "bert_prob": bert_prob,
            "qa_intent": qa_intent,
            "qa_score": qa_score,
            "match_text": qa_res["match_text"]
        }

def run_evaluation():
    if not os.path.exists(TEST_SET_PATH):
        print(f"测试集不存在: {TEST_SET_PATH}")
        return

    evaluator = HybridEvaluator()
    df_test = pd.read_csv(TEST_SET_PATH)
    
    # 兼容列名，有些 csv 可能是 'intent_name'，有些是 'ground_truth'
    gt_column = 'intent_name' if 'intent_name' in df_test.columns else 'ground_truth'
    
    results = []
    print(f"Starting hybrid evaluation on {len(df_test)} samples...")
    print(f"Logic: T_in={T_IN}, T_check={T_CHECK}, T_shadowH={T_SHADOW_H}, T_shadowL={T_SHADOW_L}")
    
    for _, row in tqdm(df_test.iterrows(), total=len(df_test)):
        query = str(row['query'])
        gt = str(row[gt_column])
        
        res = evaluator.predict(query)
        res["ground_truth"] = gt
        res["is_correct"] = (res["pred_intent"] == gt)
        results.append(res)
        
        # 频率控制，避免请求过快
        time.sleep(0.05)

    df_res = pd.DataFrame(results)
    df_res.to_csv(REPORT_PATH, index=False, encoding="utf-8-sig")
    
    acc = df_res["is_correct"].mean()
    print(f"\nEvaluation Finished!")
    print(f"Total: {len(df_res)}")
    print(f"Hybrid Top-1 Accuracy: {acc:.2%}")
    print(f"Report saved to: {REPORT_PATH}")

if __name__ == "__main__":
    run_evaluation()
