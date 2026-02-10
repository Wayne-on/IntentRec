# -*- coding: utf-8 -*-
# -*- author: Wayne.Yu -*-

""" Intent classification with macBERT + DDP + AMP + 断点续训 """

import os
import math
import json
import random
import numpy as np
from dataclasses import asdict

import torch
import torch.distributed as dist
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader, DistributedSampler, RandomSampler, SequentialSampler
from torch.nn.parallel import DistributedDataParallel as DDP

from loguru import logger
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from dataloader import IntentDataset
from modeling.intent import IntentModel
from utils import set_seed, EarlyStopping

from transformers import (
    BertTokenizer,
    AdamW,
    get_linear_schedule_with_warmup
)

from config import ArgsTrain


# +
# ------------------ 评估 ------------------
@torch.no_grad()
def evaluate(args: ArgsTrain, model, dataloader, device, local_rank):
    model.eval()
    all_labels, all_preds = [], []
    losses = []

    for batch in dataloader:
        input_ids, attention_mask, labels = [x.to(device) for x in batch]

        with autocast(enabled=args.fp16):
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )
            loss = outputs.loss
            logits = outputs.logits

        losses.append(loss.item())
        preds = torch.argmax(logits, dim=-1)
        all_labels.extend(labels.cpu().numpy().tolist())
        all_preds.extend(preds.cpu().numpy().tolist())

    # 聚合到 rank0
    loss_avg = np.mean(losses)
    acc = accuracy_score(all_labels, all_preds)
    f1_macro = f1_score(all_labels, all_preds, average="macro")
    prec = precision_score(all_labels, all_preds, average="macro")
    rec = recall_score(all_labels, all_preds, average="macro")

    if local_rank in [-1, 0]:
        logger.info(f"[Eval] loss={loss_avg:.4f}, acc={acc:.4f}, f1_macro={f1_macro:.4f}, prec={prec:.4f}, rec={rec:.4f}")

    return loss_avg, acc, f1_macro, prec, rec


# -

# ------------------ 训练主流程 ------------------
def main():
    # DDP 基本设置
    local_rank = int(os.environ.get("LOCAL_RANK", "-1"))
    if local_rank != -1:
        torch.cuda.set_device(local_rank) 
        dist.init_process_group(backend="nccl")

    args = ArgsTrain()
    # 拼路径
    os.makedirs(args.save_path, exist_ok=True)

    # 设备/GPU数
    if local_rank == -1 or args.no_cuda:
        device = torch.device("cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu")  
        n_gpu = torch.cuda.device_count() if device.type == "cuda" else 0
    else:
        device = torch.device("cuda", local_rank) 
        n_gpu = 1 #每个进程只操作一张 GPU
    args.device = device  

    if local_rank in [-1, 0]:
        logger.add(os.path.join(args.save_path, "train.log"))
        logger.info("===== Args =====")
        logger.info(json.dumps(asdict(args), ensure_ascii=False, indent=2))
        logger.info(f"local_rank={local_rank}, device={device}, n_gpu={n_gpu}, distributed={local_rank!=-1}")

    set_seed(args.seed)

    label2id = IntentDataset.get_labels(args.data_path)

    # tokenizer & dataset
    tokenizer = BertTokenizer.from_pretrained(args.pretrained_model, do_lower_case=args.do_lower_case)
    train_set = IntentDataset(args, tokenizer, label2id)
    dev_set = IntentDataset(args, tokenizer, label2id, mode="dev")


    # sampler/dataloader
    if local_rank == -1:
        train_sampler = RandomSampler(train_set)
        dev_sampler   = SequentialSampler(dev_set)
    else:
        train_sampler = DistributedSampler(train_set, shuffle=True)
        dev_sampler   = DistributedSampler(dev_set, shuffle=False)

    train_loader = DataLoader(
        train_set,
        sampler=train_sampler,
        batch_size=args.per_gpu_train_batch_size,
        collate_fn=IntentDataset.collate_fn,
        num_workers=4,
        pin_memory=True,
        drop_last=False
    )
    dev_loader = DataLoader(
        dev_set,
        sampler=dev_sampler,
        batch_size=args.per_gpu_eval_batch_size,
        collate_fn=IntentDataset.collate_fn,
        num_workers=4,
        pin_memory=True,
        drop_last=False 
    )

    # 模型
    model = IntentModel(args.pretrained_model, num_labels=len(label2id), dropout=args.dropout)
    model.to(args.device)

    # DDP 包装
    if local_rank != -1:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)
    elif n_gpu > 1:
        model = torch.nn.DataParallel(model)

    # 优化器 & 调度器
    no_decay = ["bias", "LayerNorm.weight"]
    optimizer_grouped_parameters = [
        {"params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
         "weight_decay": args.weight_decay},
        {"params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
         "weight_decay": 0.0},
    ]

    if args.max_steps > 0:
        t_total = args.max_steps
        num_train_epochs = math.ceil(args.max_steps / (len(train_loader) // args.gradient_accumulation_steps + 1)) #目标总step数 / (一个Epoch包含的Step数 + 1)
    else:
        t_total = len(train_loader) // args.gradient_accumulation_steps * args.num_train_epochs #一个Epoch包含的Step数 * Epoch数
        num_train_epochs = args.num_train_epochs

    warmup_steps = int(args.warmup_proportion * t_total)
    optimizer = AdamW(optimizer_grouped_parameters, lr=args.learning_rate, eps=args.adam_epsilon)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=t_total)

    # 断点续训
    ckpt_path = os.path.join(args.save_path, args.pth_name)
    global_step = 0
    best_f1 = -1.0
    if os.path.exists(ckpt_path):
        state = torch.load(ckpt_path, map_location="cpu")
        (model.module if hasattr(model, "module") else model).load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scheduler.load_state_dict(state["lr_scheduler_state_dict"])
        global_step = state.get("global_step", 0)
        best_f1 = state.get("best_f1", -1.0)
        if local_rank in [-1, 0]:
            logger.info(f"Loaded checkpoint from {ckpt_path} (global_step={global_step}, best_f1={best_f1:.4f})")

    # AMP
    scaler = GradScaler(enabled=args.fp16)
    early = EarlyStopping(patience=args.patience, mode="max")

    # ------------------ 训练循环 ------------------
    model.train()
    running_loss = 0.0
    for epoch in range(num_train_epochs):
        if local_rank != -1:
            train_sampler.set_epoch(epoch)

        for step, batch in enumerate(train_loader):
            input_ids, attention_mask, labels = [x.to(device) for x in batch]

            inputs = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "labels": labels
            }


            with autocast(enabled=args.fp16):
                outputs = model(**inputs)
            loss = outputs.loss/ args.gradient_accumulation_steps
            logits = outputs.logits

            scaler.scale(loss).backward()
            if (step + 1) % args.gradient_accumulation_steps == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                global_step += 1

                if local_rank in [-1, 0] and global_step % args.print_step == 0:
                    logger.info(f"[Train] epoch={epoch+1}/{num_train_epochs} step={global_step}/{t_total} loss={loss.item():.4f} lr={scheduler.get_last_lr()[0]:.2e}")

                # 周期性评估 + 保存
                if local_rank in [-1, 0] and args.do_eval and global_step % args.eval_step == 0:
                    eval_loss, acc, f1_macro, prec, rec = evaluate(args, model, dev_loader, device, local_rank)
                    # 早停依据：macro-F1
                    improved = early.step(f1_macro)
                    if improved:
                        os.makedirs(args.save_path, exist_ok=True)
                        torch.save(
                            {
                                "model_state_dict": (model.module if hasattr(model, "module") else model).state_dict(),
                                "optimizer_state_dict": optimizer.state_dict(),
                                "lr_scheduler_state_dict": scheduler.state_dict(),
                                "global_step": global_step,
                                "best_f1": f1_macro
                            },
                            ckpt_path
                        )
                        best_f1 = f1_macro
                        logger.info(f"[CKPT] improved f1={f1_macro:.4f}, saved -> {ckpt_path}")

                    if early.should_stop:
                        logger.info("[EarlyStopping] triggered.")
                        break
                if local_rank in [-1, 0] and not args.do_eval and global_step % args.print_step == 0:
                    os.makedirs(args.save_path, exist_ok=True)
                    torch.save(
                        {
                            "model_state_dict": (model.module if hasattr(model, "module") else model).state_dict(),
                            "optimizer_state_dict": optimizer.state_dict(),
                            "lr_scheduler_state_dict": scheduler.state_dict(),
                            "global_step": global_step,
                            "best_f1": best_f1
                        },
                        ckpt_path
                    )
                    logger.info(f"[CKPT] saved (no eval) -> {ckpt_path}")

            if args.max_steps > 0 and global_step >= args.max_steps:
                break

        if early.should_stop or (args.max_steps > 0 and global_step >= args.max_steps):
            break

    if local_rank in [-1, 0]:
        logger.info(f"[Finish] global_step={global_step}, best_f1={best_f1:.4f}")

    # 结束 DDP
    if local_rank != -1:
        dist.destroy_process_group()


if __name__ == "__main__":
    """
    启动示例（用 4 张卡 4,5,6,7）：
    CUDA_VISIBLE_DEVICES=4,5,6,7 torchrun --nproc_per_node=4 --nnodes=1 run.py
    CUDA_VISIBLE_DEVICES=4,5,6,7 torchrun --nproc_per_node=4 --nnodes=1 --master_port=29601 run.py
    CUDA_VISIBLE_DEVICES=4,5,6,7 python -m torch.distributed.run --nproc_per_node=4 --master_port=29601 run.py #弃用
    """
    main()


