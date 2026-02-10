# -*- coding: utf-8 -*-
# -*- author: Wayne.Yu -*-
""" intent classification model """

import torch.nn as nn
from modeling.base import BaseModel, ModelOutput


class IntentModel(BaseModel):
    def __init__(self, pretrained_model: str, num_labels: int, dropout: float = 0.1):
        super().__init__(pretrained_model)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.encoder.config.hidden_size, num_labels)

    def forward(self, input_ids, attention_mask, token_type_ids=None, labels=None):
        pooled_output = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        ).pooler_output

        pooled_output = self.dropout(pooled_output)
        logits = self.classifier(pooled_output)

        loss = None
        if labels is not None:
            loss_fn = nn.CrossEntropyLoss()
            loss = loss_fn(logits, labels)

        if loss is not None:
            return ModelOutput(loss=loss, logits=logits)
        else:
            return logits



