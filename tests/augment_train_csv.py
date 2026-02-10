import pandas as pd
import os

def augment_other_class(csv_path, faq_dir, output_path):
    print(f"Reading CSV: {csv_path}")
    df = pd.read_csv(csv_path, encoding='utf-8-sig')
    
    # List unique intents to find 'Other'
    intents = df['intent_name'].unique().tolist()
    print(f"Intents found: {intents}")
    
    # We look for '其他' or '其它' or 'Other'
    other_intent = None
    for target in ['其他', '其它', 'Other']:
        if target in intents:
            other_intent = target
            break
    
    if not other_intent:
        print("Warning: Could not find '其他' intent. Creating it.")
        other_intent = '其他'
    
    print(f"Using intent name: {other_intent}")
    
    # Get FAQ names from directory
    faq_queries = []
    for filename in os.listdir(faq_dir):
        if filename.endswith('.txt'):
            # Remove .txt and also handle the augmented suffix if needed
            # User said "exported_knowledge里面所有的文件名字"
            # Filenames like "寄送时效.txt"
            intent_name = filename.replace('.txt', '')
            faq_queries.append(intent_name)
            
    print(f"Adding {len(faq_queries)} FAQ queries to '{other_intent}' class.")
    
    # Create new rows
    new_rows = []
    for q in faq_queries:
        new_rows.append({
            'intent_id': '',  # Keep empty as seen in sample
            'intent_name': other_intent,
            'query': q,
            'lang': 'zh',
            'source': 'faq_intent_name',
            'split': 'train'
        })
    
    df_new = pd.DataFrame(new_rows)
    df_augmented = pd.concat([df, df_new], ignore_index=True)
    
    df_augmented.to_csv(output_path, index=False, encoding='utf-8-sig')
    print(f"Saved augmented CSV to {output_path}")
    print(f"Total rows: {len(df_augmented)}")

if __name__ == "__main__":
    CSV_FILE = r"d:\工作项目\intent_rec\data_file\20260128\train.csv"
    FAQ_DIR = r"d:\工作项目\intent_rec\knowledge_base\exported_knowledge"
    # Overwrite the same file as requested or save to new one? 
    # User said "在这个20260128这里面的train.csv里面的其他这个类别里面补一下数据"
    # I'll update the file directly.
    augment_other_class(CSV_FILE, FAQ_DIR, CSV_FILE)
