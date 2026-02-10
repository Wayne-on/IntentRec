# -*- coding: utf-8 -*-
"""
数据构建Step1
功能：识别聊天记录中客户的主要意图，调用大模型输出结构化标签。
输出：Excel 文件 ../data/IM进线明细-意图识别结果-人工.xlsx，每行一条样本，包含字段 query（客户话术）、intent（识别意图）、识别结果（JSON）。
说明：无
"""

import os
import time
import json
import re
import pandas as pd
import dashscope
from http import HTTPStatus
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock

# ==================== 配置区 ====================
DASHSCOPE_API_KEY = "sk-5b7164bbaa134ffe8aa88ec1941e88cc"
MODEL_NAME = "qwen3-235b-a22b"
MAX_WORKERS = 5  # 并发线程数，根据 API 限流调整
BATCH_SAVE_SIZE = 50  # 每多少条保存一次

INPUT_FILE = "../data/raw/10k_5.xlsx"
OUTPUT_FILE = "../data/raw/意图识别结果_10k_5.xlsx"
TEMP_FILE = "../data/raw/意图识别结果_10k_5_temp.xlsx"

dashscope.api_key = DASHSCOPE_API_KEY
PROMPT = """
你是一个意图识别专家，请从下列用户输入中识别出每句话表达的主要意图，并返回 JSON 数组结果。

# 任务要求：
1. 你必须从【意图列表】中选择一个最贴合的意图标签；
2. 每句话只判断一次意图，多轮对话中如果某句话是对上一句话的补充，请只保留第一句，后续句子忽略；
3. 忽略语气词、表情、机器人卡片、标点等无关内容，聚焦核心用户诉求；
4. 如果内容无法匹配任何意图，请将该意图标注为 “其他”；
5. 最终输出格式为 JSON 数组，包含原始 query 和识别出的 intent，字段名为 `query` 和 `intent`；
6. 不要输出解释、编号、概率，仅返回 JSON。

---

# 意图列表（共 55 类）：

1. 我要寄件（示例：帮我安排包裹寄送）  
2. 批量寄件（示例：我想问下如何批量下单）  
3. 寄件规则（示例：寄件标准是啥）  
4. 寄件提供包装吗（示例：你们寄东西是否提供包装）  
5. 寄送限制（示例：重量体积有限制吗）  
6. 未寄件是否收面单费（示例：单子打出来了不寄件了，收面单费吗）  
7. 国际寄件（示例：极兔可以寄海外吗）  
8. 寄快递需要实名吗（示例：寄快递要身份证吗）  
9. 快递到哪了（示例：我的快递什么时候可以到）  
10. 已签收未收到快件（示例：快递显示签收但我没拿到）  
11. 手机号查件（示例：可以通过手机号查单号不）  
12. 忘记运单号（示例：没有运单号怎么查）  
13. 找不到运单号（示例：查不到快递单号）  
14. 快递运输有物流提醒吗（示例：快递到达后会提醒我吗）  
15. 我要退回（示例：这个货我不想要了）  
16. 查网点（示例：如何查询网点电话）  
17. 查附近网点（示例：最近的快递网点在哪里）  
18. 查派件网点（示例：派件网点在哪儿）  
19. 信息更改（示例：地址填错了怎么改）  
20. 地址可以修改几次（示例：地址最多可以改几次）  
21. 改地址收费吗（示例：改地址是怎么收费的）  
22. 我要理赔（示例：快递破损了我需要赔偿）  
23. 平台退款（示例：平台买的东西要退钱）  
24. 我要加盟（示例：如何申请加盟）  
25. 重量查询（示例：我想查询快递的重量）  
26. 运费怎么算（示例：寄到上海多少钱）  
27. 寄送时效（示例：寄件几天能到）  
28. 偏远地区运输时效（示例：新疆同城送了好久）  
29. 快递运输方式有哪些（示例：你们有空运吗）  
30. 快递运输安全（示例：快递会不会暴力运输）  
31. 快递中转多次（示例：为什么我的货一直中转）  
32. 同批快件不一起送（示例：同一批快件为什么不一起送）  
33. 如何联系快递员（示例：怎么联系快递员）  
34. 快件投递方式（示例：不要放快递柜）  
35. 快递支持冷链吗（示例：你们有冷链服务吗）  
36. 快递价格优惠（示例：快递太贵了能便宜点吗）  
37. 小程序优惠券如何使用（示例：我的优惠券用不了）  
38. 什么是违禁品（示例：为什么这东西不能寄）  
39. 增值服务（示例：你们有啥额外服务吗）  
40. 运费险到账问题（示例：运费险怎么还没到账）  
41. 如何开发票（示例：我要开发票）  
42. 申请电子发票规则（示例：电子发票怎么开）  
43. 保价业务（示例：保价是怎么算的）  
44. 付款方式（示例：可以到付吗）  
45. 取件时效（示例：上门取件太慢了）  
46. 更改上门取件时间（示例：我想改上门取件的时间）  
47. 快递新规情况（示例：最新快递规定是啥）  
48. 什么是兔优达（示例：兔优达是什么）  
49. 取件码（示例：没收到取件码）  
50. 先开箱后验收（示例：可以先开箱再验收吗）  
51. 寄送品（示例：这个东西能不能寄）  
52. 我要投诉（示例：我要投诉服务）  
53. 收派员投递不规范（示例：快递送错了）  
54. 转人工（示例：我要转人工）  

---

# 示例输出：

输入：
客户: 物流信息查询
客户: 取消订单

输出：
[
  {"query": "物流信息查询", "intent": "快递到哪了"},
  {"query": "取消订单", "intent": "我要退回"}
]

---

# 用户内容（请处理下列文本）：
"""

# ==================== 核心逻辑 ====================

save_lock = Lock()

def robust_json_parser(text):
    """鲁棒的 JSON 提取器，防止 LLM 输出多余文本"""
    try:
        # 尝试寻找数组结构的 JSON
        match = re.search(r'\[.*\]', text, re.DOTALL)
        if match:
            return json.loads(match.group())
        return json.loads(text)
    except Exception:
        return None

def extract_intent_with_retry(text: str, max_retries: int = 3) -> dict:
    """带指数退避重试的意图提取"""
    prompt_text = PROMPT + text
    
    for i in range(max_retries):
        try:
            response = dashscope.Generation.call(
                model=MODEL_NAME,
                prompt=prompt_text,
                enable_thinking=False,
                timeout=120,
            )
            
            if response.status_code == HTTPStatus.OK:
                content = response.output.choices[0].message.content.strip()
                parsed = robust_json_parser(content)
                if parsed is not None:
                    return {
                        "识别结果": parsed,
                        "query": [d.get("query", "") for d in parsed],
                        "intent": [d.get("intent", "") for d in parsed]
                    }
                else:
                    raise ValueError(f"JSON 解析失败: {content[:100]}...")
            else:
                raise RuntimeError(f"API 错误: {response.code} - {response.message}")
                
        except Exception as e:
            wait_time = (i + 1) * 2  # 指数退避: 2, 4, 6s
            if i < max_retries - 1:
                time.sleep(wait_time)
            else:
                return {"识别结果": [], "query": [], "intent": [], "error": str(e)}

def extract_customer_queries(text):
    """提取聊天中的客户发言"""
    if pd.isna(text): return []
    return re.findall(r"客户:\s*(.+)", str(text))

def process_single_row(index, customer_text):
    """单行处理函数，供并发调用"""
    if not customer_text or not customer_text.strip():
        return index, {"识别结果": [], "query": [], "intent": []}
    
    result = extract_intent_with_retry(customer_text)
    return index, result

# ==================== 主流程 ====================

def main():
    # 1. 读取与数据清洗
    print(f"[Step] 正在加载数据: {INPUT_FILE}")
    df = pd.read_excel(INPUT_FILE)
    
    # 按照原脚本逻辑过滤
    df_filtered = df[df["机器人聊天记录"].notna()].copy()
    
    def is_manual_intent_first(chat):
        try:
            first_user_text = chat.split("客户:")[1].split("机器人:")[0]
            return "人工" in first_user_text
        except: return False

    df_filtered["首句话提到人工"] = df_filtered["机器人聊天记录"].apply(is_manual_intent_first)
    df = df_filtered[~df_filtered["首句话提到人工"]].copy()

    # 预处理文本串
    df["客户文本串"] = df["机器人聊天记录"].map(lambda x: "\n".join(
        [f"客户: {utt}" for utt in extract_customer_queries(x)]
    ))

    # 2. 准备断点续传
    if "识别结果" not in df.columns:
        df["识别结果"] = None
        df["query"] = None
        df["intent"] = None

    # 找出待处理的索引
    todo_df = df[df["识别结果"].isna()]
    print(f"[Info] 总样本数: {len(df)}, 待处理: {len(todo_df)}")

    if len(todo_df) == 0:
        print("[Info] 没有待处理数据，退出。")
        return

    # 3. 并发执行
    results_count = 0
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_to_idx = {
            executor.submit(process_single_row, idx, row["客户文本串"]): idx 
            for idx, row in todo_df.iterrows()
        }
        
        pbar = tqdm(as_completed(future_to_idx), total=len(todo_df), desc="意图识别进度")
        for future in pbar:
            idx, res = future.result()
            
            # 填回 DataFrame
            df.at[idx, "识别结果"] = res["识别结果"]
            df.at[idx, "query"] = res["query"]
            df.at[idx, "intent"] = res["intent"]
            
            results_count += 1
            
            # 定期保存
            if results_count % BATCH_SAVE_SIZE == 0:
                with save_lock:
                    df.to_excel(TEMP_FILE, index=False)

    # 4. 最终保存
    df.to_excel(OUTPUT_FILE, index=False)
    if os.path.exists(TEMP_FILE):
        os.remove(TEMP_FILE)
    print(f"[Finish] ✅ 处理完毕。输出文件: {OUTPUT_FILE}")

if __name__ == "__main__":
    main()




