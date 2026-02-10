"""
临时脚本：修正大模型抽取的结构化数据中的错误标准意图类别名称
"""
import pandas as pd
import ast

# 输入/输出路径
input_excel_path = "../data/raw/IM进线明细-意图识别结果-人工.xlsx"
output_excel_path = "../data/raw/IM进线明细-意图识别结果-人工_修正后.xlsx"

# 读取 Excel
df = pd.read_excel(input_excel_path)

# --- 1. 修改 "intent" 列 ---
if "intent" in df.columns:
    df["intent"] = df["intent"].replace("批量下单", "批量寄件")

# --- 2. 修改 "识别结果" 列 ---
def fix_recognize_result(val):
    if pd.isna(val):
        return val
    try:
        data = ast.literal_eval(val)
        if isinstance(data, list):
            for item in data:
                if "intent" in item and item["intent"] == "批量下单":
                    item["intent"] = "批量寄件"
        return str(data)  # 转回字符串存储
    except Exception:
        return val

if "识别结果" in df.columns:
    df["识别结果"] = df["识别结果"].apply(fix_recognize_result)

# 保存修正后的文件
df.to_excel(output_excel_path, index=False)

print(f"✅ 已完成替换，结果保存到：{output_excel_path}")
