import os
import pandas as pd

# ================= 配置区 =================
# 原始混合测试集 (CSV)
ORIGINAL_TEST_SET = r"d:\工作项目\intent_rec\data_file\20251105\train.csv"
# 知识库所在的文件夹 (用于提取合法 FAQ 分类)
KB_DIR = r"d:\工作项目\intent_rec\knowledge_base\exported_knowledge_augmented"
# 输出路径
OUTPUT_CSV = r"d:\工作项目\intent_rec\tests\faq_test_set.csv"

def prepare_faq_test_set():
    # 1. 获取合法的 FAQ 意图名 (从文件名提取，去掉 _augmented.txt)
    if not os.path.exists(KB_DIR):
        print(f"Error: 知识库目录不存在 {KB_DIR}")
        return
    
    faq_intents = set()
    for filename in os.listdir(KB_DIR):
        if filename.endswith("_augmented.txt"):
            intent_name = filename.replace("_augmented.txt", "")
            faq_intents.add(intent_name)
    
    print(f"从知识库中识别出 {len(faq_intents)} 个合法 FAQ 分类。")

    # 2. 读取原始测试集
    if not os.path.exists(ORIGINAL_TEST_SET):
        print(f"Error: 找不到原始测试集 {ORIGINAL_TEST_SET}")
        return
    
    try:
        # 读取 CSV
        df = pd.read_csv(ORIGINAL_TEST_SET)
        
        # CSV 直接使用标准列名
        intent_col = 'intent_name'
        query_col = 'query'
        
        if intent_col not in df.columns or query_col not in df.columns:
            # 兜底：如果列名不对，尝试根据子串查找
            valid_cols = df.columns.tolist()
            for col in valid_cols:
                if "intent" in str(col).lower(): intent_col = col
                if "query" in str(col).lower(): query_col = col
        
        print(f"使用的列名: 意图列={intent_col}, Query列={query_col}")

        # 3. 过滤交集
        # 去掉空行
        df = df.dropna(subset=[intent_col, query_col])
        
        # 将意图列转换为字符串并去空格
        df[intent_col] = df[intent_col].astype(str).str.strip()
        
        # 过滤 (只保留知识库中存在的意图)
        df_faq = df[df[intent_col].isin(faq_intents)].copy()
        
        # 4. 格式化输出为 eval_faq.py 需要的格式 (query, ground_truth)
        df_target = pd.DataFrame({
            "query": df_faq[query_col],
            "ground_truth": df_faq[intent_col]
        })
        
        df_target.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")
        print(f"成功从约 {len(df)} 条训练数据中筛选出 {len(df_target)} 条 FAQ 测试用例。")
        print(f"结果已保存至: {OUTPUT_CSV}")

    except Exception as e:
        print(f"处理过程中出错: {e}")

if __name__ == "__main__":
    prepare_faq_test_set()
