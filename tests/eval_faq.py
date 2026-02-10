import os
import time
import requests
import pandas as pd
from tqdm import tqdm
from typing import List, Dict, Any, Optional

# ================= 配置区 =================
# 测试集路径 (CSV 格式，需要包含 'query' 和 'ground_truth' 列)
TEST_SET_PATH = r"d:\工作项目\intent_rec\tests\faq_test_set.csv"
# 评估报告输出目录 (文件名会自动带上时间戳)
REPORT_DIR = r"d:\工作项目\intent_rec\tests"
TIMESTAMP = time.strftime("%Y%m%d_%H%M%S")
REPORT_PATH = os.path.join(REPORT_DIR, f"faq_eval_report_{TIMESTAMP}.csv")

# Dify 配置 (复用你提供的 API 地址和 Key)
API_URL = "https://alg-difyplatform.yunlu-tech.cn/v1/workflows/run"
API_KEY = "app-m22gluanKZ1hH8nPcBrQwnit"

def call_dify_retrieval(query: str, timeout: int = 60) -> Dict[str, Any]:
    """
    调用 Dify 工作流进行检索测试
    """
    payload = {
        "inputs": {
            "inputs": str(query),
        },
        "response_mode": "blocking",
        "user": "eval_user",
    }

    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
    }

    try:
        resp = requests.post(API_URL, json=payload, headers=headers, timeout=timeout)
        if resp.status_code == 200:
            resp_json = resp.json()
            # 解析 Dify 返回的 metadata 和 score
            # 注意：请根据你 Dify 工作流结束节点的实际输出 key 进行适配
            outputs = resp_json.get("data", {}).get("outputs", {})
            return {
                "success": True,
                "pred_intent": outputs.get("intent"), 
                "score": outputs.get("score", 0),          
                "match_text": outputs.get("match_text", "") 
            }
        else:
            return {"success": False, "error": f"HTTP {resp.status_code}"}
    except Exception as e:
        return {"success": False, "error": str(e)}

def run_evaluation():
    if not os.path.exists(TEST_SET_PATH):
        print(f"找不到测试集文件: {TEST_SET_PATH}")
        # 创建一个空模板方便用户填充
        df_template = pd.DataFrame(columns=["query", "ground_truth"])
        df_template.to_csv(TEST_SET_PATH, index=False)
        print(f"已生成测试集模板，请填充后再运行。")
        return

    df_test = pd.read_csv(TEST_SET_PATH)
    results = []
    
    print(f"开始评估，总样本数: {len(df_test)}")
    
    for _, row in tqdm(df_test.iterrows(), total=len(df_test)):
        query = row['query']
        gt = row['ground_truth']
        
        ret = call_dify_retrieval(query)
        
        if ret["success"]:
            is_correct = (str(ret["pred_intent"]) == str(gt))
            results.append({
                "query": query,
                "ground_truth": gt,
                "pred_intent": ret["pred_intent"],
                "score": ret["score"],
                "match_text": ret["match_text"],
                "is_correct": is_correct,
                "error": ""
            })
        else:
            results.append({
                "query": query,
                "ground_truth": gt,
                "pred_intent": "ERROR",
                "score": 0,
                "match_text": "",
                "is_correct": False,
                "error": ret["error"]
            })
        
        time.sleep(0.1) # 稍微控制频率

    # 转为 DataFrame 并生成报表
    df_res = pd.DataFrame(results)
    df_res.to_csv(REPORT_PATH, index=False, encoding="utf-8-sig")
    
    # 统计核心指标
    total = len(df_res)
    correct = df_res["is_correct"].sum()
    acc = correct / total if total > 0 else 0
    
    print("\n" + "="*30)
    print(f"评估完成！")
    print(f"总样本数: {total}")
    print(f"Top-1 准确率: {acc:.2%}")
    print(f"详细结果已保存至: {REPORT_PATH}")
    print("="*30)

if __name__ == "__main__":
    run_evaluation()
