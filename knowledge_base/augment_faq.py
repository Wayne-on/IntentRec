import os
import time
import requests
from tqdm import tqdm
from typing import List, Dict, Any, Optional

# ================= 配置区 =================
# 你的知识库 txt 文件夹路径
KB_DIR = r"d:\工作项目\intent_rec\knowledge_base\exported_knowledge"
# 输出目录路径
OUTPUT_DIR = r"d:\工作项目\intent_rec\knowledge_base\exported_knowledge_augmented"
# 生成结果的后缀（如果想直接覆盖原文件，保持为 ""）
FILE_SUFFIX = "_augmented" 

# 确保输出目录存在
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)
    print(f"创建输出目录: {OUTPUT_DIR}")

# Dify 配置
API_URL = "https://alg-difyplatform.yunlu-tech.cn/v1/workflows/run"
API_KEY = "app-wYZH1JaJeHpv08AEndRzePP6"

def analyze_data_sync(
    standard_question: str,
    existing_content: str,
    max_retries: int = 3,
    retry_delay: float = 1.0,
    timeout: int = 60,
) -> Dict[str, Any]:
    """
    调用 Dify workflow run（blocking 同步）
    """
    payload = {
        "inputs": {
            "standard_question": str(standard_question),
            "existing_content": str(existing_content),
        },
        "response_mode": "blocking",
        "user": "batch_user",
    }

    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
    }

    last_err: Optional[str] = None
    for attempt in range(max_retries + 1):
        try:
            resp = requests.post(API_URL, json=payload, headers=headers, timeout=timeout)
            try:
                resp_json = resp.json()
            except Exception:
                resp_json = {"raw_text": resp.text}

            if resp.status_code == 200:
                return {"success": True, "output": resp_json}

            last_err = f"HTTP {resp.status_code}: {resp_json}"

        except Exception as e:
            last_err = f"Request failed: {repr(e)}"

        if attempt < max_retries:
            time.sleep(retry_delay * (2 ** attempt))  # 指数退避

    return {"success": False, "error": last_err or "All retries failed"}

def call_llm(standard_question, existing_questions):
    """
    使用 Dify 工作流生成相似问
    """
    existing_content_str = "\n".join([f"- {q}" for q in existing_questions])
    
    res = analyze_data_sync(standard_question, existing_content_str)
    
    if res["success"]:
        # 根据 Dify Workflow 的标准返回结构解析输出
        # 通常在 data -> outputs -> [你的输出变量名]
        # 这里假设输出变量名为 "text" 或 "result"，请根据你 Dify 工作流的结束节点配置修改
        outputs = res["output"].get("data", {}).get("outputs", {})
        
        # 尝试常见的输出 key，或者你可以固定为你写死的那个
        new_text = outputs.get("text") or outputs.get("result") or outputs.get("output")
        
        if new_text:
            return new_text.strip()
        else:
            print(f"\n[警告] Dify 返回成功但未找到输出字段。完整返回: {res['output']}")
            return ""
    else:
        print(f"\n[错误] 调用 Dify 失败: {res['error']}")
        return ""

# ================= 逻辑区 =================

def process_kb():
    if not os.path.exists(KB_DIR):
        print(f"路径不存在: {KB_DIR}")
        return

    files = [f for f in os.listdir(KB_DIR) if f.endswith(".txt")]
    print(f"找到 {len(files)} 个知识库文件，准备开始异步扩充...")

    for filename in tqdm(files, desc="Augmenting FAQs"):
        standard_question = os.path.splitext(filename)[0]
        file_path = os.path.join(KB_DIR, filename)
        
        try:
            # 1. 读取原有内容
            with open(file_path, 'r', encoding='utf-8') as f:
                old_lines = [line.strip() for line in f.readlines() if line.strip()]
            
            # 2. 调用 Dify 工作流
            new_content = call_llm(standard_question, old_lines)
            if not new_content:
                continue
                
            # 3. 合并并去重
            # 某些 LLM 可能会返回序号（1. 2. ），建议这里做简单的清洗
            import re
            new_lines = []
            for line in new_content.split('\n'):
                line = line.strip()
                if not line: continue
                # 去掉行首的序号（如 "1. " 或 "1、"）
                line = re.sub(r'^(\d+[\.、\s]+|[a-zA-Z][\.、\s]+)', '', line).strip()
                if line: new_lines.append(line)

            total_lines = list(dict.fromkeys(old_lines + new_lines))
            
            # 4. 写入文件到新目录
            target_filename = f"{standard_question}{FILE_SUFFIX}.txt"
            target_path = os.path.join(OUTPUT_DIR, target_filename)
                
            with open(target_path, 'w', encoding='utf-8') as f:
                f.write("\n".join(total_lines))
            
            # Dify workflow 本身有耗时，不需要额外睡太久
            time.sleep(0.2) 
            
        except Exception as e:
            print(f"处理文件 {filename} 时发生错误: {e}")

if __name__ == "__main__":
    process_kb()
    print("\n所有 FAQ 扩充任务结束！")
