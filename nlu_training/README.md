# NLU Training - 意图识别训练模块

本模块负责意图识别模型的训练、评估以及推理引擎的导出。基于 MacBERT 架构，集成了分布式训练、混合精度加速以及 TensorRT 部署优化。

## 核心架构设计

### 1. 配置中心 (`config.py`)
使用 `Dataclass` 实现，收口所有配置：
- **ArgsTrain**: 涵盖模型版本、路径、训练超参（LR、Epochs、Batch Size）以及高级控制（DDP、AMP、早停指标）。
- **ArgsEngine**: 专用于模型部署导出，定义 ONNX/TensorRT 的转换参数。

### 2. 模型结构 (`modeling/`)
- **BaseModel**: 基于 `transformers.BertModel` 的轻量级封装，支持灵活的 Pooling 配置。
- **IntentModel**: 经典的句级分类器，提取 BERT 的 `pooler_output` 经过 Dropout 和 Linear 层输出类别 logits。

### 3. 数据处理 (`dataloader.py`)
- **IntentDataset**: 负责 CSV 数据的加载与 Tokenization。
- **标签管理**: 通过 `get_labels` 动态解析数据目录，确保训练与推理阶段的索引一致性。

### 4. 训练与工程化
- `predictor.py`: **[新]** 统一推理与测试工具（支持批量与单条）。
  - **单条预测 (top_k)**: 支持显示前 K 个最高概率的意图，便于调试“模棱两可”的句子。
- `run.py`: 核心训练脚本，支持分布式与混合精度。
集成了一系列工业级特性：
- **分布式训练 (DDP)**: 支持多卡并行计算，吞吐量线性提升。
- **混合精度 (AMP)**: 开启 FP16 显著提升训练速度并节省显存。
- **鲁棒性**: 支持完整的断点续训 (Resume) 和验证集 F1 早停 (Early Stopping)。

### 5. 部署优化
- **TensorRT 转换**: 提供 `.plan` 引擎导出能力，实现在线推理的极速响应。
- **Softmax 导出配置**: 
  - 通过 `--with-softmax` 参数决定导出后的 Engine 直接输出 **概率 (Probabilities)** 还是原始 **分值 (Logits)**。
  - **建议**：如果下游服务直接使用结果，建议开启；如果需要进行多模型融合或复杂的后处理，则建议关闭。

## 运行环境
- Python 3.8+
- PyTorch & Transformers
- NVIDIA TensorRT (用于模型加速导出)

---

> [!TIP]
> 更多关于设计决策与训练技巧的深度分析，请参阅：[notes.md](file:///d:/工作项目/intent_rec/nlu_training/notes.md)
