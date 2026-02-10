# -*- coding: utf-8 -*-
# -*- author: Wayne.Yu -*-
""" base model """

from dataclasses import dataclass
from typing import Optional
import torch
import torch.nn as nn
from transformers import BertModel


@dataclass
class ModelOutput:
    loss: Optional[torch.Tensor] = None
    logits: torch.Tensor = None


class BaseModel(nn.Module):
    def __init__(self, pretrained_model: str, add_pooling_layer: bool = True):
        super().__init__()
        self.encoder = BertModel.from_pretrained(
            pretrained_model_name_or_path=pretrained_model,
            add_pooling_layer=add_pooling_layer
        )

