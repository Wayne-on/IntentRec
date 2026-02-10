# -*- coding: utf-8 -*-
# -*- author: shuhang -*-

import os
import torch
import pandas as pd
from tqdm import tqdm
from torch.utils.data import Dataset

class InputExample:
    def __init__(self, guid, text, label=None):
        self.guid = guid
        self.text = text
        self.label = label

class InputFeature:
    def __init__(self, input_ids, attention_mask, label_id=None):
        self.input_ids = input_ids
        self.attention_mask = attention_mask
        self.label_id = label_id

# +
class IntentDataset(Dataset):
    def __init__(self, args, tokenizer, label2id, mode="train"):
        super().__init__()
        self.args = args
        self.tokenizer = tokenizer
        self.label2id = label2id
        self.data = self.to_examples(data_path=os.path.join(args.data_path, f"{mode}.csv"))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.convert(self.data[idx])

    def convert(self, example: InputExample):
        encodings = self.tokenizer(
            example.text,
            max_length=self.args.max_length,
            truncation=True,
            padding="max_length",
            return_token_type_ids=False
        )
        label_id = self.label2id[example.label]
        return InputFeature(
            input_ids=encodings["input_ids"],
            attention_mask=encodings["attention_mask"],
            label_id=label_id
        )

    @staticmethod
    def to_examples(data_path):
        df = pd.read_csv(data_path)
        examples = []
        for i, row in enumerate(tqdm(df.itertuples(), total=len(df))):
            examples.append(InputExample(
                guid=str(i),
                text=str(row.query),
                label=row.intent_name
            ))
        return examples
    
    @classmethod
    def get_labels(cls, data_path, filename="labels.csv"):
        label2id = {}
        with open(os.path.join(data_path, filename), "r", encoding="utf-8-sig") as ft:
            for i, line in enumerate(ft):
                label2id[line.strip()] = i
        return label2id

    @classmethod
    def collate_fn(cls, features):
        input_ids = torch.tensor([f.input_ids for f in features], dtype=torch.long)
        attention_mask = torch.tensor([f.attention_mask for f in features], dtype=torch.long)
        labels = torch.tensor([f.label_id for f in features], dtype=torch.long)
        return input_ids, attention_mask, labels
