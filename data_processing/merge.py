# +
"""
临时脚本：将转人工数据与通用数据集合并
"""
import pandas as pd

# 读取两个 CSV 文件
df1 = pd.read_csv("../data/train/train_llm_generated_0915.csv", encoding="utf-8-sig")
df2 = pd.read_csv("../data/train/train_augmented_0915.csv", encoding="utf-8-sig")
# df3 = pd.read_csv("../data/train/train_10k_3.csv")
# df4 = pd.read_csv("../data/train/train_10k_4.csv")
# df5 = pd.read_csv("../data/train/train_10k_5.csv")

# 合并（按行拼接）
merged_df = pd.concat([df1, df2], ignore_index=True).drop_duplicates()

# 保存结果
merged_df.to_csv("../data/train/train_mix_0915.csv", index=False, encoding="utf-8-sig")
# +
# import pandas as pd

# # 读取文件（以 CSV 为例）
# df = pd.read_csv("../data/train/train_mix_0915_balanced.csv")

# # 原地去重（按整行去重）
# df.drop_duplicates(inplace=True)

# # （可选）保存去重后的结果
# df.to_csv("../data/train/train_mix_0915_balanced_deduplicated.csv", index=False)

