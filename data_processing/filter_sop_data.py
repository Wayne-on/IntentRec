# -*- coding: utf-8 -*-
# -*- author: Wayne.Yu -*-

import os
import pandas as pd
from loguru import logger

def filter_qa_intents(
    data_dir="data_file/20251105", 
    kb_dir="knowledge_base/exported_knowledge",
    output_dir=None,
    output_suffix="_sop"
):
    """
    从训练数据中删除属于 QA 范畴的意图类别。
    对于 test.csv，将其重命名为 '其他' 而不是删除。
    """
    # 1. 获取所有 QA 意图类别名 (基于知识库导出的文件名)
    if not os.path.exists(kb_dir):
        logger.error(f"知识库目录不存在: {kb_dir}")
        return

    qa_intents = [
        f.replace(".txt", "") 
        for f in os.listdir(kb_dir) 
        if f.endswith(".txt")
    ]
    logger.info(f"识别到 {len(qa_intents)} 个 QA 意图类别")

    # 2. 准备输出目录
    if output_dir is None:
        output_dir = data_dir
        
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        logger.info(f"创建输出目录: {output_dir}")

    # 3. 处理数据文件
    files_to_process = ["train.csv", "test.csv", "dev.csv"]
    
    for filename in files_to_process:
        file_path = os.path.join(data_dir, filename)
        if not os.path.exists(file_path):
            logger.warning(f"跳过不存在的文件: {file_path}")
            continue
            
        logger.info(f"正在处理: {filename}")
        df = pd.read_csv(file_path)
        
        if "intent_name" not in df.columns:
            logger.error(f"文件 {filename} 缺少 'intent_name' 列")
            continue
            
        # 清理列名和数据中的空格
        df["intent_name"] = df["intent_name"].astype(str).str.strip()
        
        # 处理逻辑：test.csv 改名为“其他”，其他文件直接剔除
        is_qa = df["intent_name"].isin(qa_intents)
        qa_count = is_qa.sum()

        if filename == "test.csv":
            # 对于 test.csv，将 QA 类别重命名为 "其他"
            df.loc[is_qa, "intent_name"] = "其他"
            df_processed = df
            logger.info(f"文件 {filename}: 将 {qa_count} 条 QA 数据重命名为 '其他'")
        else:
            # 对于其他文件，过滤掉 QA 类别
            df_processed = df[~is_qa]
            logger.info(f"文件 {filename}: 删除了 {qa_count} 条 QA 数据, 剩余 {len(df_processed)} 条")
        
        # 保存结果
        output_name = filename.replace(".csv", f"{output_suffix}.csv")
        output_path = os.path.join(output_dir, output_name)
        df_processed.to_csv(output_path, index=False, encoding="utf-8-sig")
        logger.info(f"结果已保存至: {output_path}")

        # 打印当前剩余的类别统计
        remaining_intents = df_processed["intent_name"].value_counts()
        logger.info(f"剩余类别数: {len(remaining_intents)}")
        logger.debug(f"剩余类别预览:\n{remaining_intents.head(20)}")

def main():
    import argparse
    parser = argparse.ArgumentParser(description="从训练数据中剔除 QA 意图")
    parser.add_argument("--data_dir", type=str, help="训练数据源目录 (如 data_file/20251105)")
    parser.add_argument("--output_dir", type=str, help="结果输出目录 (如 data_file/20260128)")
    parser.add_argument("--kb_dir", type=str, help="知识库导出目录")
    args_cli = parser.parse_args()

    # 如果没传参，使用脚本当前目录推导的默认值
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    
    default_data_dir = os.path.join(project_root, "data_file", "20251105")
    default_output_dir = os.path.join(project_root, "data_file", "20260128")
    default_kb_dir = os.path.join(project_root, "knowledge_base", "exported_knowledge")

    target_data_dir = args_cli.data_dir if args_cli.data_dir else default_data_dir
    target_output_dir = args_cli.output_dir if args_cli.output_dir else default_output_dir
    target_kb_dir = args_cli.kb_dir if args_cli.kb_dir else default_kb_dir

    filter_qa_intents(
        data_dir=target_data_dir,
        output_dir=target_output_dir,
        kb_dir=target_kb_dir
    )

if __name__ == "__main__":
    main()
