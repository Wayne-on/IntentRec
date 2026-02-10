# -*- coding: utf-8 -*-
# -*- author: Wayne.Yu -*-

import os
import sys
import pandas as pd

# 将项目根目录添加到 pythonpath，以便导入 config
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.append(project_root)

# 尝试从不同可能的路径导入 config
try:
    from nlu_training.config import ArgsTrain
except ImportError:
    try:
        from config import ArgsTrain
    except ImportError:
        # 兜底：如果无法导入，手动定义必要的路径
        @dataclass
        class ArgsTrain:
            model_version: str = "20260128"
            root_path: str = os.getcwd() # 或者硬编码
            data_path: str = os.path.join(root_path, f"data_file/{model_version}")
            save_path: str = os.path.join(root_path, f"data_file/{model_version}/weights")

def main():
    args = ArgsTrain()

    # ---- 读取 train.csv ----
    # 优先读取目标目录下的 train.csv
    train_csv = os.path.join(args.data_path, "train.csv")
    if not os.path.exists(train_csv):
        print(f"[Error] 未找到训练数据: {train_csv}")
        return

    print(f"[Info] 正在从 {train_csv} 提取标签...")
    df = pd.read_csv(train_csv)
    labels = sorted(df["intent_name"].unique().tolist())

    # ---- 保存为 CSV (无表头) ----
    os.makedirs(args.save_path, exist_ok=True)
    out_csv = os.path.join(args.save_path, "labels.csv")
    
    # 直接将 Series 保存，header=False 去除表头
    pd.Series(labels).to_csv(out_csv, index=False, header=False, encoding="utf-8-sig")
    
    print(f"[Info] 已生成 {len(labels)} 个标签")
    print(f"[Info] Label CSV 已保存到 {out_csv} (无表头)")

if __name__ == "__main__":
    main()
