# -*- coding: utf-8 -*-
# -*- author: Wayne.Yu -*-

import os
import torch
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from transformers import BertTokenizer
from config import ArgsTrain
from modeling.intent import IntentModel
from dataloader import IntentDataset

# +
@torch.no_grad()
def main():
    args = ArgsTrain()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---- label 映射（用 train.csv） ----
    label2id = IntentDataset.get_labels(args.data_path)
    id2label = {i: l for l, i in label2id.items()}
    
    # ---- tokenizer ----
    tokenizer = BertTokenizer.from_pretrained(args.pretrained_model, do_lower_case=args.do_lower_case)

    # ---- 加载 test.csv ----
    test_csv = os.path.join(args.data_path, "test.csv")
    df = pd.read_csv(test_csv)

    # ---- 模型加载 ----
    model = IntentModel(args.pretrained_model, num_labels=len(label2id), dropout=args.dropout)
    ckpt = torch.load(os.path.join(args.save_path, args.pth_name), map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()

    # ---- 预测 ----
    preds_str, labels_true_str, rows_out = [], [], []
    skipped = 0
    softmax = torch.nn.Softmax(dim=-1)
    threshold = 0.85  # 置信度阈值

    for _, row in df.iterrows():
        text, label = row["query"], row["intent_name"]

        if label not in label2id:
            skipped += 1
            continue

        enc = tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=args.max_length,
            return_tensors="pt"
        )
        enc = {k: v.to(device) for k, v in enc.items()}

        logits = model(**enc)
        probs = softmax(logits).cpu().numpy()[0]

        max_prob = np.max(probs)
        pred_id = int(np.argmax(probs))
        pred_label = id2label[pred_id]

        # 阈值判定：如果最大概率小于阈值，归位 "其他"
        if max_prob < threshold:
            pred_label = "其他"

        preds_str.append(pred_label)
        labels_true_str.append(label)

        rows_out.append({
            "query": text,
            "true_label": label,
            "pred_label": pred_label,
            "max_prob": float(np.round(max_prob, 4)),
            "pred_probs": np.round(probs, 4).tolist()  # 全部概率向量
        })

    # ---- 计算指标 ----
    acc = accuracy_score(labels_true_str, preds_str)
    f1_macro = f1_score(labels_true_str, preds_str, average="macro")
    prec = precision_score(labels_true_str, preds_str, average="macro")
    rec = recall_score(labels_true_str, preds_str, average="macro")

    print(f"[Test] Samples={len(labels_true_str)}, Skipped={skipped}, Threshold={threshold}")
    print(f"[Test] Accuracy = {acc:.4f}")
    print(f"[Test] Macro-F1 = {f1_macro:.4f}")
    print(f"[Test] Precision = {prec:.4f}")
    print(f"[Test] Recall = {rec:.4f}")

    # ---- 保存结果 ----
    out_file = os.path.join(args.save_path, "test_predictions.csv")
    pd.DataFrame(rows_out).to_csv(out_file, index=False, encoding="utf-8-sig")
    print(f"[Test] 详细预测结果已保存到 {out_file}")


# -

if __name__ == "__main__":
    main()

