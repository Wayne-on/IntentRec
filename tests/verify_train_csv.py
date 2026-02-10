import pandas as pd
import sys

def verify_csv(file_path):
    print(f"Reading {file_path}")
    # Try different encodings
    for enc in ['utf-8-sig', 'gbk', 'utf-8']:
        try:
            df = pd.read_csv(file_path, encoding=enc)
            print(f"Successfully read with {enc}")
            intents = df['intent_name'].unique()
            print("Unique Intents:")
            for intent in intents:
                # Use repr to see actual characters if terminal fails
                print(f" - {intent} (repr: {repr(intent)})")
            
            other_rows = df[df['intent_name'] == '其他']
            print(f"Count of '其他': {len(other_rows)}")
            if len(other_rows) > 0:
                print("Sample '其他' queries:")
                print(other_rows['query'].head().tolist())
            
            return enc
        except Exception as e:
            print(f"Failed with {enc}: {e}")
    return None

if __name__ == "__main__":
    verify_csv(r"d:\工作项目\intent_rec\data_file\20260128\train.csv")
