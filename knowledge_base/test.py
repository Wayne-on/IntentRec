import pandas as pd
df = pd.read_excel('d:/工作项目/IM在线客服/向量化存储/IM知识导出.xlsx')
print(df.columns.tolist())
print(df.head(2))