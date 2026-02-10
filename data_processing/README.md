```python
# 数据处理流程
##Step1: extractor.py 
调用LLM 基于真实线上数据生成意图标签（qwen3）
## Step2: train_filter.py
将大模型抽取的结构化识别结果转化为标准训练格式，专用于清洗训练数据使用。每行包含 intent_name、query、lang、source、split 等字段。自动过滤无效意图（55 标准意图以外）、无效 query（手机号、运单号、纯数字），并应用统一文本清洗函数（线上线下保持统一）。
## Step3: 人工校验
主要针对 尾部类、小腰部类 进行人了人工校验（删除错误标签）与补充(针对样本数小于30的补充至30条，基于GPT5)
## Step4：build_longtail.py
针对已经 校验且初步补充的 尾部类与小腰部类，分别调用qwen3分别扩充至200与300条
## Step5: balance_dataset.py
下采样 头部类 至900条，其他类 至 120条（可适当调整）。且去重
## Step 6: generate_label.py
读取训练集 `train.csv`，提取所有唯一的意图标签并按顺序排队，生成无表头的 `labels.csv` 供模型训练使用。
## （可选）Step 7： 高级数据精炼与过滤 (Best-in-Class Workflow)
为了追求极致的模型效果，建议采用以下工业界最佳实践对 LLM 生成的大规模数据进行精炼：

| 步骤 | 操作目标 | 解决的问题 |
| :--- | :--- | :--- |
| **1. 向量化 (Embedding)** | 使用 Sentence-BERT 等模型将 Query 转换为向量 | 为后续聚类和计算多样性提供基础。 |
| **2. 聚类 (Clustering)** | 将每个意图下的 Query 自动分为不同的语义簇（Cluster） | **多样性**：确保每个子语义场景（Sub-scenes）都有样本覆盖。 |
| **3. 质量评分 (Scoring)** | 基于 PPL、规则或 LLM 给单条样本打分 | **质量**：排除乱码、幻觉、口语化极差的废料。 |
| **4. 代表性筛选 (Diversity Selection)** | 在每个簇内按评分重排，筛选出 Top 样本 | **冗余**：防止同质化问法占据过多配额。 |
| **5. 难样本挖掘 (Hard Mining)** | 特意保留聚类边缘（靠近其他意图边界）的样本 | **边界感**：提高模型区分相似意图的能力。 |

```python
# 核心逻辑
# Embedding -> Clustering -> Quality Scoring -> Representative Selection
```



## 说明
fix_tmp.py为首次Step1 LLM prompt写错类别，修正大模型抽取的结构化数据中的错误标准意图类别名称
merge.py为合并训练集
analyzer.py用于统计训练集中的 intent 分布
```
