import os
import torch
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from transformers import BertTokenizer
from config import ArgsTrain
from modeling.intent import IntentModel
from dataloader import IntentDataset

@torch.no_grad()
def main():
    args = ArgsTrain()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---- 加载 label 映射 ----
    label2id = IntentDataset.get_labels(args.data_path)
    id2label = {i: l for l, i in label2id.items()}

    # ---- tokenizer ----
    tokenizer = BertTokenizer.from_pretrained(args.pretrained_model, do_lower_case=args.do_lower_case)

    # ---- 加载模型 ----
    model = IntentModel(args.pretrained_model, num_labels=len(label2id), dropout=args.dropout)
    ckpt = torch.load(os.path.join(args.save_path, args.pth_name), map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()

    # ---- 手动输入一条测试 ----
    text = """{你好}"""

    # 编码
    enc = tokenizer(
        text,
        truncation=True,
        padding="max_length",
        max_length=args.max_length,
        return_tensors="pt"
    )
    enc = {k: v.to(device) for k, v in enc.items()}

    # 模型预测
    logits = model(**enc)
    probs = torch.nn.Softmax(dim=-1)(logits).cpu().numpy()[0]

    pred_id = int(np.argmax(probs))
    pred_label = id2label[pred_id]

    # 输出结果
    print("\n===== 预测结果 =====")
    print(f"输入文本：{text}")
    print(f"预测类别：{pred_label}")
    print(f"预测概率向量：{np.round(probs, 4).tolist()}")

if __name__ == "__main__":
    main()

