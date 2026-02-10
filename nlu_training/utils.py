# -*- coding: utf-8 -*-
# -*- author: Wayne.Yu -*-

import torch
import random
import numpy as np


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# +
class EarlyStopping:
    def __init__(self, patience=3, mode="max"):
        self.patience = patience
        self.mode = mode
        self.best = -float("inf") if mode == "max" else float("inf")
        self.num_bad = 0

    def step(self, value):
        improved = (value > self.best) if self.mode == "max" else (value < self.best)
        if improved:
            self.best = value
            self.num_bad = 0
            return True
        else:
            self.num_bad += 1
            return False

    @property
    def should_stop(self):
        return self.num_bad >= self.patience
    
def np_softmax(x):
    x -= np.max(x, axis=1, keepdims=True)
    x = np.exp(x) / np.sum(np.exp(x), axis=1, keepdims=True)

    return x
# -


