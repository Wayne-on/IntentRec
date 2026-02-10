# -*- coding: utf-8 -*-
import pandas as pd

# ==================== 配置区 ====================
INPUT_FILE = "../data/train/train_mix_0915.csv"
OUTPUT_FILE = "../data/train/train_mix_0915_balanced.csv"

# 采样阈值设置
OTHER_SAMPLE_THRESHOLD = 150
OTHER_TARGET_COUNT = 120

HEAD_SAMPLE_THRESHOLD = 900
HEAD_TARGET_COUNT = 900
# ================================================

def main():
    # 读取原始文件
    print(f"[Step] 正在加载数据: {INPUT_FILE}")
    df = pd.read_csv(INPUT_FILE, encoding="utf-8-sig")

    balanced = []

    for intent, group in df.groupby("intent_name"):
        if intent == "其他":
            # 特殊处理：下采样
            if len(group) > OTHER_SAMPLE_THRESHOLD:
                balanced.append(group.sample(n=OTHER_TARGET_COUNT, random_state=43))
            else:
                balanced.append(group)
        else:
            # 通用处理：下采样
            if len(group) > HEAD_SAMPLE_THRESHOLD:
                balanced.append(group.sample(n=HEAD_TARGET_COUNT, random_state=43))
            else:
                balanced.append(group)

    # 合并结果
    df_balanced = pd.concat(balanced, ignore_index=True).drop_duplicates()

    # 保存文件
    df_balanced.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")

    print(f"✅ 已保存均衡数据到 {OUTPUT_FILE}，总样本数 {len(df_balanced)}")

if __name__ == "__main__":
    main()

