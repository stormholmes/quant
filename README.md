# CSI800 股票多因子选股模型 (Transformer + Walk-Forward)

基于 Transformer 架构的日频量化选股模型，针对 CSI800 成分股，利用 **滚动时间窗（Walk-Forward）** 进行训练与回测，集成丰富的技术因子、股票 ID 嵌入以及截面注意力机制，目标为预测未来 3 日截面中性化收益率。

---

## ✨ 主要特点

- **高性能特征工程**：自动计算 20+ 技术因子（动量、波动率、RSI、量价关系、高阶矩、Parkinson 波动率等），并进行截面标准化。
- **股票 ID 嵌入**：为每只股票学习独立的“基因”向量，捕捉个股特异性的时序模式。
- **多尺度卷积 + Transformer**：利用不同尺度的卷积提取局部时序模式，再通过多层 Transformer 捕获长程依赖。
- **截面注意力（Cross‑Sectional Attention）**：在同一交易日内对不同股票进行交互，模拟市场资金博弈。
- **定制损失函数**：结合 Huber 损失、IC 损失与配对排序损失，直接优化预测的排序能力。
- **滚动回测（Walk‑Forward）**：以 4 年（48 个月）为初始训练集，每季度（3 个月）滚动微调，贴近真实交易场景。
- **EMA 与早停**：指数移动平均权重与早停策略提升泛化性能。

---

## 📁 项目结构
├── config.py # 全局配置（路径、超参数、特征列表）
├── dataset.py # PyTorch Dataset，支持数据增强
├── factor.py # 技术因子计算函数
├── loss.py # 自定义量化回归损失（Huber + IC + Rank）
├── model.py # StockTransformer 模型定义
├── preprocess.py # 序列数据生成（使用 as_strided 加速）
├── train.py # 训练、评估、IC 计算逻辑
├── main.py # 主入口，运行 Walk-Forward 滚动回测
└── README.md # 本文件


---

## 🚀 快速开始

### 1. 环境准备

Python 3.8+，推荐使用虚拟环境。

```bash
pip install torch pandas numpy scipy scikit-learn tqdm pyarrow
```

### 2. 修改配置

DATA_PATH = "csi800_full_10y.parquet"
SEQ_LENGTH = 120          # 历史窗口长度（交易日）
EPOCHS_BASE = 40          # 初始训练轮数
EPOCHS_FINETUNE = 15      # 每次微调轮数
LR_BASE = 0.0003
LR_FINETUNE = 0.00005

### 3. 运行回测

```bash
python main.py
```


## StockTransformer 结构示意
输入特征 (B, T, F) + 股票ID (B)
       │
       ├── Stock Embedding (B, T, embed_dim)
       └── 特征拼接 (B, T, F+embed_dim)
                │
         Feature Projection → (B, T, d_model)
                │
         + 可学习位置编码
                │
         MultiScaleConv1d (核大小 3/5/9)
                │
         DropPathTransformerLayer × N
                │
         LayerNorm
                │
    ┌───────────┴───────────┐
    │ 取最后一个时间步输出   │
    │  (B, d_model)         │
    └───────────┬───────────┘
                │
        截面注意力（按日期掩码）
                │
        回归头 → (B, 1)
