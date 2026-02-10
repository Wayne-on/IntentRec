import os
import pandas as pd
import numpy as np
from tqdm import tqdm

# ================= 配置区 =================
# 指定评估报告路径 (包含 bert_intent, bert_prob, qa_intent, qa_score, ground_truth 列)
# 如果你没有这个文件，请先运行 eval_hybrid.py 生成一个
REPORT_PATH = r"d:\工作项目\intent_rec\tests\hybrid_eval_report_LATEST.csv" 
TRAIN_DATA_PATH = r"d:\工作项目\intent_rec\data_file\20260128\train.csv"

# 阈值搜索范围
T_IN = 0.85          # SOP 进入阈值 (固定)
T_CHECK = 0.75       # SOP 澄清阈值 (固定)

# 搜索范围: 0.80 到 1.00，步长 0.01
SHADOW_H_RANGE = np.arange(0.80, 1.01, 0.01)
SHADOW_L_RANGE = np.arange(0.80, 1.01, 0.01)

def simulate_predict(row, t_in, t_check, t_shadow_h, t_shadow_l, sop_classes):
    """模拟 eval_hybrid.py 中的决策逻辑"""
    bert_intent = str(row['bert_intent'])
    bert_prob = float(row['bert_prob'])
    qa_intent = str(row['qa_intent'])
    qa_score = float(row['qa_score'])
    
    # 1. 影子强纠偏 (Shadow Override)
    if qa_score >= t_shadow_h:
        return qa_intent

    # 2. SOP 流程执行
    elif bert_intent in sop_classes and bert_prob >= t_in:
        return bert_intent

    # 3. SOP 指令澄清
    elif bert_intent in sop_classes and t_check <= bert_prob < t_in:
        if qa_score >= t_shadow_l:
            return qa_intent
        else:
            return bert_intent

    # 4. 回落 QA 链路
    else:
        return qa_intent

def optimize():
    if not os.path.exists(REPORT_PATH):
        print(f"错误: 找不到报告文件 {REPORT_PATH}")
        print("请在脚本中修改 REPORT_PATH 指向你真实的评估结果文件。")
        return

    # 1. 加载数据
    print(f"Loading report from {REPORT_PATH}...")
    df = pd.read_csv(REPORT_PATH)
    
    # 获取 SOP Classes
    df_train = pd.read_csv(TRAIN_DATA_PATH, encoding='utf-8-sig')
    sop_classes = set([l for l in df_train['intent_name'].unique().tolist() if l != "其他"])
    print(f"Total SOP classes: {len(sop_classes)}")

    best_acc = 0.0
    best_params = (0, 0)
    results = []

    # 2. 网格搜索
    print("Starting grid search for T_SHADOW_H and T_SHADOW_L...")
    
    # 预先提取需要的列，加速循环
    data_list = df[['bert_intent', 'bert_prob', 'qa_intent', 'qa_score', 'ground_truth']].to_dict('records')
    
    total_steps = len(SHADOW_H_RANGE) * len(SHADOW_L_RANGE)
    with tqdm(total=total_steps) as pbar:
        for th in SHADOW_H_RANGE:
            for tl in SHADOW_L_RANGE:
                # 约束：强纠偏阈值通常应该 >= 澄清区纠偏阈值
                if th < tl:
                    pbar.update(1)
                    continue
                
                correct = 0
                for row in data_list:
                    pred = simulate_predict(row, T_IN, T_CHECK, th, tl, sop_classes)
                    if pred == str(row['ground_truth']):
                        correct += 1
                
                acc = correct / len(df)
                results.append({'T_SHADOW_H': th, 'T_SHADOW_L': tl, 'accuracy': acc})
                
                if acc > best_acc:
                    best_acc = acc
                    best_params = (th, tl)
                
                pbar.update(1)

    # 3. 输出结果
    df_results = pd.DataFrame(results)
    df_results = df_results.sort_values(by='accuracy', ascending=False)
    
    print("\n" + "="*40)
    print("BEST THRESHOLDS FOUND:")
    print(f"T_SHADOW_H: {best_params[0]:.2f}")
    print(f"T_SHADOW_L: {best_params[1]:.2f}")
    print(f"Max Accuracy: {best_acc:.2%}")
    print("="*40)
    
    print("\nTop 10 Combinations:")
    print(df_results.head(10).to_string(index=False))

if __name__ == "__main__":
    optimize()
