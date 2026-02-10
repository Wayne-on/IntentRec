# NLU Core Module 技术细节与设计笔记

## 1. 模型输出的语义化设计 (`ModelOutput`)
```python
@dataclass
class ModelOutput:
    loss: Optional[torch.Tensor] = None
    logits: torch.Tensor = None
```
- **好处**：极其优雅，代码可读性强，不再需要通过索引（如 `outputs[0]`）来访问，语义清晰。
- **最佳实践**：已将 `torch.FloatTensor` 统一规范为现代的 `torch.Tensor`。

## 2. 特征池化与 Tanh 压缩的权衡
- **原理**：Tanh 像一个过滤网，它去掉了噪声，但也损失了灵敏度。
- **思考**：对于 55 类这种比较精细的意图识别，“灵敏度”往往比“平滑度”更重要。饱和区的特征压缩可能抹平类间差异。
- **后续优化**：可以尝试 `add_pooling_layer=False`。
  - **补充**：Pooler 层包含 Linear + Tanh。直接提取 `[CLS]` 位的原生 `last_hidden_state` 往往能保留更高维度的特征原始差异。

## 3. 统一的训练与推理接口
```python
loss = None
if labels is not None:
    loss_fn = nn.CrossEntropyLoss()
    loss = loss_fn(logits, labels)

if loss is not None:
    return ModelOutput(loss=loss, logits=logits)
else:
    return logits
```
- **好处**：这种设计非常优雅，同时兼顾了**离线训练**（计算 Loss）与**在线推理**（仅需 Logits）的需求。
  - **补充**：这种内聚设计让 `run.py` 的主循环极其简洁，也方便未来更换不同的 Loss 函数而不影响外部逻辑。

## 4. 现代张量构造与类型规范
- **改进**：将 `input_ids = torch.LongTensor([f.input_ids for f in features])` 改为 `input_ids = torch.tensor([f.input_ids for f in features], dtype=torch.long)`。
  - **补充**：显式指定 `dtype` 更加专业；在特定场景下，使用 `torch.as_tensor()` 能避免不必要的内存拷贝，进一步压榨性能。

## 5. 训练步数与梯度累积公式
- **公式**：`总 Step 数 = (样本数 / Batch Size) * Epoch 数`。
  - **补充**：在启用**梯度累积 (Gradient Accumulation)** 时，务必执行 `loss = loss / accumulation_steps` 来对梯度进行归一化。这是保证在模拟大 Batch 时学习率平稳的关键。

## 6. 差异化参数衰减 (Weight Decay Exclusion)
- **排除逻辑**：`no_decay = ["bias", "LayerNorm.weight"]`。
- **原因**：这些参数负责偏置和缩放，强行参与“减肥（衰减）”会破坏模型的数值稳定性。这是训练 BERT 类模型的工业标准策略。
- **代码实现**：
  ```python
  no_decay = ["bias", "LayerNorm.weight"]
  optimizer_grouped_parameters = [
      {"params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
       "weight_decay": args.weight_decay},
      {"params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
       "weight_decay": 0.0},
  ]
  optimizer = AdamW(optimizer_grouped_parameters, lr=args.learning_rate, eps=args.adam_epsilon)
  ```

## 7. 高性能混合精度训练 (AMP)
- **核心组件**：利用 `autocast`（自动切换 FP16/FP32）节省显存并加速；利用 `GradScaler` 解决 FP16 范围窄导致的“梯度下溢”问题。
- **代码实现**：
  ```python
  # 1. 初始化
  scaler = GradScaler(enabled=args.fp16)

  # 2. 前向传播 (自动切换精度)
  with autocast(enabled=args.fp16):
      outputs = model(**inputs)
  loss = outputs.loss / args.gradient_accumulation_steps

  # 3. 反向传播与梯度更新
  scaler.scale(loss).backward()
  if (step + 1) % args.gradient_accumulation_steps == 0:
      scaler.unscale_(optimizer) # 先还原梯度大小
      torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm) # 梯度裁剪
      scaler.step(optimizer)     # 更新参数
      scaler.update()            # 动态调整缩放比例
  ```
