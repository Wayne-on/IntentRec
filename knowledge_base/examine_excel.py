import pandas as pd

try:
    import os
    file_path = os.path.join(os.path.dirname(__file__), 'IM知识导出.xlsx')
    df = pd.read_excel(file_path)
    with open('excel_preview.txt', 'w', encoding='utf-8') as f:
        f.write("Columns:\n")
        f.write(', '.join([str(c) for c in df.columns]))
        f.write("\n\nFirst 5 rows:\n")
        # Write first 5 rows as string
        f.write(df.head(5).to_string())
        
        f.write("\n\nColumn mapping guess:\n")
        for i, col in enumerate(df.columns):
            f.write(f"Index {i}: {col}\n")

except Exception as e:
    with open('excel_preview.txt', 'w', encoding='utf-8') as f:
        f.write(f"Error: {e}")
