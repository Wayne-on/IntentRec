import pandas as pd
import os
import re
import logging
from typing import List

# Setup logging
log_file = os.path.join(os.path.dirname(__file__), 'export_log.txt')
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# Console Handler
c_handler = logging.StreamHandler()
c_handler.setLevel(logging.INFO)

# File Handler
f_handler = logging.FileHandler(log_file, encoding='utf-8')
f_handler.setLevel(logging.INFO)

# Create formatters and add it to handlers
format_str = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
c_handler.setFormatter(format_str)
f_handler.setFormatter(format_str)

# Add handlers to the logger
logger.addHandler(c_handler)
logger.addHandler(f_handler)

def sanitize_filename(filename: str) -> str:
    """Removes invalid characters from a filename."""
    # Remove characters that are illegal in Windows filenames
    return re.sub(r'[\\/*?:"<>|]', "", filename).strip()

def export_knowledge_base(file_path: str, output_dir: str):
    """
    Reads an Excel file, filters by '答案' not null, and exports unique '标准问题'
    along with its similarity questions to individual .txt files.
    """
    if not os.path.exists(file_path):
        logger.error(f"Input file not found: {file_path}")
        return

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        logger.info(f"Created output directory: {output_dir}")

    try:
        # 1. Load the data
        logger.info(f"Reading {file_path}...")
        df = pd.read_excel(file_path)

        # 2. Filter data (Remove rows where '答案' is null)
        # Assuming NaN, empty strings, or strings that only contain whitespace are considered "empty"
        initial_count = len(df)
        df_filtered = df.dropna(subset=['答案']).copy()
        
        # Further filter to ensure '答案' is not just whitespace
        df_filtered = df_filtered[df_filtered['答案'].astype(str).str.strip() != ""]
        
        filtered_count = len(df_filtered)
        logger.info(f"Filtered out {initial_count - filtered_count} entries with empty answers. {filtered_count} entries remaining.")

        if df_filtered.empty:
            logger.warning("No data found after filtering. Exiting.")
            return

        # 3. Group by '标准问题'
        grouped = df_filtered.groupby('标准问题')
        
        files_created = 0
        total_questions = 0
        
        for standard_q, group in grouped:
            # Skip if standard_q is None or empty
            if pd.isna(standard_q) or str(standard_q).strip() == "":
                continue
                
            # 4. Get all similarity questions
            similar_questions = group['相似问题'].dropna().astype(str).str.strip().unique().tolist()
            
            # Filter out similarity questions that are the same as standard question
            content_list = [str(standard_q).strip()]
            for sq in similar_questions:
                if sq.lower() != str(standard_q).strip().lower():
                    content_list.append(sq)

            # 5. Generate content string
            line_count = len(content_list)
            content = "\n".join(content_list)

            # 6. Save to file
            safe_filename = sanitize_filename(str(standard_q)) + ".txt"
            target_path = os.path.join(output_dir, safe_filename)

            try:
                with open(target_path, 'w', encoding='utf-8') as f:
                    f.write(content)
                files_created += 1
                total_questions += line_count
                logger.info(f"Exported: {safe_filename} ({line_count} lines)")
            except Exception as e:
                logger.error(f"Failed to write file {target_path}: {e}")

        logger.info("-" * 30)
        logger.info(f"Export Summary:")
        logger.info(f"Total files created in '{os.path.basename(output_dir)}': {files_created}")
        logger.info(f"Total unique questions mapped: {total_questions}")
        logger.info("-" * 30)

    except Exception as e:
        logger.exception(f"An error occurred during export: {e}")

if __name__ == "__main__":
    # Configuration - Use relative paths based on script location
    base_dir = os.path.dirname(__file__)
    INPUT_EXCEL = os.path.join(base_dir, 'IM知识导出.xlsx')
    OUTPUT_FOLDER = os.path.join(base_dir, 'exported_knowledge')
    
    # Run the export
    export_knowledge_base(INPUT_EXCEL, OUTPUT_FOLDER)
