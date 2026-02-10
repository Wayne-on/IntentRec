# -*- coding: utf-8 -*-
# -*- author: Wayne.Yu -*-

import os
import pandas as pd
from loguru import logger

def analyze_dataset(data_path):
    """
    统计并显示数据集中的意图分布
    """
    if not os.path.exists(data_path):
        logger.error(f"文件不存在: {data_path}")
        return

    logger.info(f"正在分析文件: {data_path}")
    
    # 尝试不同编码读取
    try:
        df = pd.read_csv(data_path, encoding="utf-8-sig")
    except Exception:
        df = pd.read_csv(data_path, encoding="gbk")

    if "intent_name" not in df.columns:
        logger.error("数据集中缺少 'intent_name' 列")
        return

    # 1. 统计总体分布
    count_stats = df["intent_name"].value_counts()
    percent_stats = df["intent_name"].value_counts(normalize=True) * 100

    # 2. 构造汇总表格
    summary = pd.DataFrame({
        "意图名称": count_stats.index,
        "样本数量": count_stats.values,
        "占比 (%)": percent_stats.values.round(2)
    })

    print("\n" + "="*50)
    print(f" 数据集分布分析: {os.path.basename(data_path)}")
    print("="*50)
    print(summary.to_string(index=False))
    print("="*50)
    print(f"总计样本数: {len(df)}")
    print(f"总计类别数: {len(count_stats)}")
    print("="*50 + "\n")

    # 3. 统计 Query 长度分布 (字符数)
    df["query_len"] = df["query"].astype(str).apply(len)
    avg_len = df["query_len"].mean()
    max_len = df["query_len"].max()
    logger.info(f"平均 Query 长度: {avg_len:.2f}")
    logger.info(f"最大 Query 长度: {max_len}")

    return summary

def main():
    import argparse
    parser = argparse.ArgumentParser(description="意图识别数据集分析工具")
    parser.add_argument("--file", type=str, help="要分析的 CSV 文件路径")
    args = parser.parse_args()

    # 默认路径
    if not args.file:
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        args.file = os.path.join(project_root, "data_file", "20260128", "train.csv")

    analyze_dataset(args.file)

if __name__ == "__main__":
    main()
