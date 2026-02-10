# -*- coding: utf-8 -*-
"""
数据构建 Step2
功能：将大模型抽取的结构化识别结果转化为标准训练格式，专用于清洗训练数据使用。
输出：CSV 文件 ../data/train/train.csv，每行包含 intent_name、query、lang、source、split 等字段。
说明：自动过滤无效意图（55 标准意图以外）、无效 query（手机号、运单号、纯数字），并应用统一文本清洗函数（线上线下保持统一）。
"""

import os
import re
import json
import csv
import argparse
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from utils.clean_text import clean_text

def robust_load_json(data):
    """尝试多种方式解析大模型输出的识别结果"""
    if pd.isna(data) or not str(data).strip():
        return []
    
    data_str = str(data).strip()
    # 1. 尝试直接 json.loads
    try:
        return json.loads(data_str)
    except:
        pass
    
    # 2. 尝试用正则表达式提取 [] 里的内容后再解析
    try:
        match = re.search(r'\[.*\]', data_str, re.DOTALL)
        if match:
            return json.loads(match.group())
    except:
        pass

    # 3. 兜底尝试用 eval (兼容 ast.literal_eval 的旧格式)
    import ast
    try:
        return ast.literal_eval(data_str)
    except:
        return []

def is_invalid_query(query: str) -> bool:
    """过滤无效 query：纯数字、纯字母、或单号格式"""
    q = (query or "").strip()
    if not q or len(q) < 2:
        return True
    if re.fullmatch(r"[\d\s\-]+", q): # 纯数字/符号
        return True
    if re.fullmatch(r"[a-z\s]+", q, flags=re.IGNORECASE): # 纯英文
        return True
    if re.fullmatch(r"JT\d+", q, flags=re.IGNORECASE): # 运单号
        return True
    return False

def filter_and_format(input_file, output_file, intent_json):
    """核心过滤与格式化逻辑"""
    project_root = Path(__file__).resolve().parents[1]
    data_dir = project_root / "data"
    
    # 载入标准意图
    with open(intent_json, "r", encoding="utf-8") as f:
        intent_data = json.load(f)
    standard_intents = {item["intent_name"] for item in intent_data}

    print(f"[Step] 正在处理: {input_file}")
    df = pd.read_excel(input_file)
    
    output_rows = []
    header = ["intent_id", "intent_name", "query", "lang", "source", "split"]

    for _, row in tqdm(df.iterrows(), total=len(df), desc="清洗过滤中"):
        extracted_data = robust_load_json(row.get("识别结果"))
        if not isinstance(extracted_data, list):
            continue

        for item in extracted_data:
            if not isinstance(item, dict): continue
            
            query = (item.get("query") or "").strip()
            intent = (item.get("intent") or "").strip()

            if not query or not intent: continue
            if is_invalid_query(query): continue
            if intent not in standard_intents: continue

            # 统一文本清洗
            cleaned_query = clean_text(
                query,
                convert_full2half_flag=True,
                remove_exception_char_flag=True,
                convert_tra_flag=True,
            ).strip()

            if not cleaned_query: continue

            output_rows.append(["", intent, cleaned_query, "zh", "real", "train"])

    # 去重
    seen = set()
    dedup_rows = []
    for r in output_rows:
        q_key = r[2].lower()
        if q_key not in seen:
            seen.add(q_key)
            dedup_rows.append(r)

    # 写入结果
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(dedup_rows)

    print(f"[Finish] ✅ 处理完成。原始样本: {len(output_rows)} -> 去重后: {len(dedup_rows)}")
    print(f"[Finish] 结果已保存至: {output_file}")

def main():
    parser = argparse.ArgumentParser(description="Clean and filter LLM-extracted intent data.")
    parser.add_argument("--input", default="../data/raw/意图识别结果_10k_5.xlsx", help="LLM 识别结果路径")
    parser.add_argument("--output", default="../data/train/train_10k_5.csv", help="清洗后保存路径")
    parser.add_argument("--intent_conf", default="../data/train/intent_category.json", help="标准意图配置文件路径")
    
    args = parser.parse_args()
    filter_and_format(args.input, args.output, args.intent_conf)

if __name__ == "__main__":
    main()



