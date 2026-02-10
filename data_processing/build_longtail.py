# -*- coding: utf-8 -*-
import json
import random
import re
import csv
from typing import List
import dashscope
import pandas as pd

# ==================== 配置区 ====================
DASHSCOPE_API_KEY = "sk-5b7164bbaa134ffe8aa88ec1941e88cc"
MODEL_NAME = "qwen3-235b-a22b"

# 输入输出路径
INPUT_FILE = "../data/train/train_augmented_0915.csv"
OUTPUT_FILE = "../data/train/train_llm_generated_0915.csv"

# 扩充目标设置
TAIL_TARGET_COUNT = 200  # 尾部类目标总数
MID_TARGET_COUNT = 300   # 小腰部类目标总数

# 每次生成数量
GEN_BATCH_SIZE_TAIL = 20
GEN_BATCH_SIZE_MID = 10

# 类别定义
TAIL_INTENTS = [
    "寄快递需要实名吗", "快递运输方式有哪些", "国际寄件", "寄送限制", "地址可以修改几次",
    "我要加盟", "小程序优惠券如何使用", "如何开发票", "寄件提供包装吗", "快递运输安全", "改地址收费吗",
    "同批快件不一起送", "快递价格优惠", "增值服务", "批量寄件", "寄件规则", "快递支持冷链吗",
    "保价业务", "未寄件是否收面单费", "偏远地区运输时效", "快递新规情况", "先开箱后验收", "什么是兔优达",
    "运费险到账问题", "快递运输有物流提醒吗"
]

MID_INTENTS = [
    "平台退款", "更改上门取件时间", "快递中转多次", "忘记运单号"
]

# ================================================

dashscope.api_key = DASHSCOPE_API_KEY

def extract_json(text: str):
    """尝试从模型输出中提取 JSON 数组"""
    try:
        return json.loads(text)
    except:
        # 正则提取 JSON 数组
        match = re.search(r"\[.*\]", text, re.S)
        if match:
            return json.loads(match.group(0))
        else:
            raise ValueError(f"模型输出不是合法 JSON: {text[:200]}...")

def generate_queries(intent_name: str, examples: List[str], n: int = 20) -> List[str]:
    prompt = f"""你是一个极兔速递快递客服训练语料生成助手。请根据意图“{intent_name}”，并参考下面的真实用户问题，补充生成 {n} 个不同但合理的用户提问。

【用户真实问题示例】
{chr(10).join(['- ' + q for q in examples])}

【生成要求】
1. 所有问题必须与意图“{intent_name}”保持高度相关。
2. 表达方式要自然，模拟真实用户口吻，包含口语化、简短问法和完整问法。
3. 严格控制问题长度分布：
   - 短问句：占比约30%，简洁直接（如“到账了吗”“能改几次”）。
   - 中问句：占比约50%，语义完整（如“退货运费险一般多久到账”）。
   - 长问句：占比约20%，包含场景化或详细表述（如“我退货已经三天了运费险赔付什么时候能退到我的卡上呢”）。
4. 避免与示例完全重复，但可以在语义上保持相似。
5. 输出格式：只输出一个 JSON 数组，每个元素是一个字符串，不能包含其他解释性文字。
"""

    response = dashscope.Generation.call(
        model=MODEL_NAME,
        prompt=prompt,
        enable_thinking=False,
        temperature=1.2,
        top_p=0.95,
    )
    raw_output = response.output.choices[0].message.content.strip()
    print(raw_output)
    return extract_json(raw_output)

def main():
    # 读取 CSV 文件
    print(f"[Step] 正在加载数据: {INPUT_FILE}")
    df = pd.read_csv(INPUT_FILE, encoding="utf-8-sig")

    # 以追加写入方式，避免中途崩溃丢数据
    with open(OUTPUT_FILE, "a", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["intent_id", "intent_name", "query", "lang", "source", "split"])
        if f.tell() == 0:  # 文件为空时写 header
            writer.writeheader()

        # =============== 尾部类处理 (TAIL_INTENTS) ===============
        for intent in TAIL_INTENTS:
            df_filter = df[df["intent_name"] == intent].copy()
            intent_samples_num = len(df_filter)
            print(f"[Process] 类别: {intent}, 当前样本数: {intent_samples_num}")

            shuffled = df_filter["query"].sample(frac=1, random_state=42).tolist()
            pointer = 0

            while intent_samples_num < TAIL_TARGET_COUNT:
                examples = shuffled[pointer:pointer+3]
                if len(examples) < 3:
                    pointer = 0
                    examples = shuffled[pointer:pointer+3]
                pointer += 3

                ans_list = generate_queries(intent_name=intent, examples=examples, n=GEN_BATCH_SIZE_TAIL)

                if not ans_list:
                    print(f"[跳过] {intent} 本次未生成内容")
                    continue

                for q in ans_list:
                    writer.writerow({
                        "intent_id": "",
                        "intent_name": intent,
                        "query": q,
                        "lang": "zh",
                        "source": "llm",
                        "split": "train"
                    })
                    intent_samples_num += 1
                    if intent_samples_num >= TAIL_TARGET_COUNT + 40: # 留出一点余裕
                        break


        # =============== 小腰部类处理 (MID_INTENTS) ===============
        for intent in MID_INTENTS:
            df_filter = df[df["intent_name"] == intent].copy()
            intent_samples_num = len(df_filter)
            print(f"[Process] 类别: {intent}, 当前样本数: {intent_samples_num}")

            shuffled = df_filter["query"].sample(frac=1, random_state=42).tolist()
            pointer = 0

            while intent_samples_num < MID_TARGET_COUNT:
                examples = shuffled[pointer:pointer+4]
                if len(examples) < 4:
                    pointer = 0
                    examples = shuffled[pointer:pointer+4]
                pointer += 4

                ans_list = generate_queries(intent_name=intent, examples=examples, n=GEN_BATCH_SIZE_MID)

                if not ans_list:
                    print(f"[跳过] {intent} 本次未生成内容")
                    continue

                for q in ans_list:
                    writer.writerow({
                        "intent_id": "",
                        "intent_name": intent,
                        "query": q,
                        "lang": "zh",
                        "source": "llm",
                        "split": "train"
                    })
                    intent_samples_num += 1
                    if intent_samples_num >= MID_TARGET_COUNT + 40: # 留出一点余裕
                        break

    print(f"✅ 生成完成，数据已追加保存到 {OUTPUT_FILE}")

if __name__ == "__main__":
    main()

# -


