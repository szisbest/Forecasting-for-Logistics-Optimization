# 深度学习物流时间序列预测 — Forecasting for Logistics Optimization

> 基于深度学习的时序预测方法在物流路径优化中的应用研究

---
## 📌 项目概述

本项目是**研究项目**的完整代码与实验复现仓库，围绕以下核心问题展开：

> **如何利用深度学习时序预测技术，准确预测物流配送过程中的关键指标（如配送时间、需求流量），从而优化物流路径规划？**

### 研究内容

1. **时序预测模型构建**：基于 LSTM、GRU、TCN 等深度学习模型，构建物流场景下的多步时序预测模型
2. **多源特征融合**：融合时间特征、空间特征、外部影响因素（天气、节假日等），提升预测精度
3. **路径优化应用**：将预测结果作为先验信息，嵌入路径优化算法（Dijkstra、遗传算法等），实现动态路径规划
4. **对比实验分析**：与 ARIMA、Prophet、XGBoost 等基准方法进行全面的精度与计算开销对比

---

## 🗂️ 项目结构

```
.
├── README.md                          # 项目说明文档
├── requirements.txt                    # Python 依赖包
├── config.py                          # 全局配置文件
│
├── data/                              # 数据目录
│   ├── raw/                           # 原始数据集
│   ├── processed/                     # 预处理后的数据
│   └── sample/                        # 示例数据集
│
├── models/                            # 模型实现
│   ├── __init__.py
│   ├── lstm.py                        # LSTM 模型
│   ├── gru.py                         # GRU 模型
│   ├── tcn.py                         # Temporal Convolutional Network
│   ├── transformer_time.py            # Time-Series Transformer
│   ├── baseline_arima.py              # ARIMA 基线模型
│   ├── baseline_prophet.py            # Facebook Prophet 基线
│   ├── baseline_xgboost.py            # XGBoost 基线模型
│   └── ensemble.py                    # 模型集成策略
│
├── preprocessing/                     # 数据预处理
│   ├── __init__.py
│   ├── data_loader.py                 # 数据加载与划分
│   ├── feature_engineering.py         # 特征工程
│   ├── normalizer.py                   # 数据归一化
│   └── augmentation.py                 # 数据增强
│
├── training/                          # 模型训练
│   ├── __init__.py
│   ├── trainer.py                     # 通用训练器
│   ├── validator.py                   # 验证与早停
│   └── hyperopt.py                   # 超参数搜索
│
├── evaluation/                        # 模型评估
│   ├── __init__.py
│   ├── metrics.py                    # 评估指标（MAE/MSE/RMSE/MAPE/SMAPE）
│   ├── visualizer.py                 # 结果可视化
│   └── analyze_errors.py             # 误差分析
│
├── optimization/                       # 路径优化
│   ├── __init__.py
│   ├── dijkstra.py                   # Dijkstra 最短路径
│   ├── genetic_algorithm.py           # 遗传算法路径优化
│   ├── ant_colony.py                 # 蚁群算法
│   └── dynamic_route.py              # 动态路径规划（融入预测结果）
│
├── experiments/                       # 实验脚本
│   ├── exp_model_compare.py          # 模型对比实验
│   ├── exp_ablation.py               # 消融实验
│   ├── exp_feature_importance.py     # 特征重要性分析
│   ├── exp_compute_cost.py           # 计算开销对比实验
│   └── run_all_experiments.py        # 一键运行全部实验
│
├── notebooks/                        # Jupyter Notebook 分析
│   ├── 01_data_exploration.ipynb     # 数据探索
│   ├── 02_feature_analysis.ipynb     # 特征分析
│   ├── 03_model_training.ipynb       # 模型训练
│   └── 04_results_visualization.ipynb # 结果可视化
│
├── logs/                             # 训练日志
│   └── tensorboard/                  # TensorBoard 日志
│
├── saved_models/                     # 保存的模型权重
│   ├── lstm_best.pt
│   ├── gru_best.pt
│   └── tcn_best.pt
│
└── results/                         # 实验结果
    ├── figures/                     # 图表输出
    ├── tables/                      # 表格数据（CSV/LaTeX）
    └── reports/                    # 实验报告
```

---

## 🔧 环境配置

### 系统要求

- **Python** ≥ 3.9
- **GPU**（推荐 NVIDIA CUDA ≥ 11.7，用于加速深度学习训练）

### 依赖安装

```bash
# 克隆项目
git clone https://github.com/your-username/deep-learning-logistics-forecasting.git
cd deep-learning-logistics-forecasting

# 创建虚拟环境（推荐）
python -m venv venv
# Windows
venv\Scripts\activate
# Linux / macOS
source venv/bin/activate

# 安装依赖
pip install -r requirements.txt
```

### requirements.txt 核心依赖

```
# 深度学习框架
torch>=2.0.0
torchvision>=0.15.0

# 时序数据处理
pandas>=2.0.0
numpy>=1.24.0
scikit-learn>=1.3.0
statsmodels>=0.14.0          # ARIMA
prophet>=1.1.0               # Facebook Prophet

# 梯度提升（基线对比）
xgboost>=2.0.0
lightgbm>=4.0.0

# 实验记录
tensorboard>=2.13.0
optuna>=3.0.0                # 超参数优化
mlflow>=2.0.0               # 实验管理

# 可视化
matplotlib>=3.7.0
seaborn>=0.12.0
plotly>=5.14.0

# 工具库
tqdm>=4.65.0
pyyaml>=6.0
wandb>=0.15.0               # (可选) 在线实验追踪
```

---

## 📊 数据说明

### 数据来源

本项目使用以下数据集（或根据实际情况替换）：

| 数据集 | 描述 | 时间跨度 | 采样粒度 |
|--------|------|----------|----------|
| Logistics-Delivery-Time | 物流配送时间数据集 | 6个月 | 每小时 |
| Traffic-Flow-Urban | 城市交通流量数据 | 12个月 | 每15分钟 |
| Supply-Chain-Demand | 供应链需求时序数据 | 2年 | 每日 |

> 📌 **提示**：如使用真实物流企业数据，请联系导师获取授权并做脱敏处理。

### 数据格式

```csv
timestamp,warehouse_id,region,demand,delivery_time,weather,is_holiday,temperature,distance_km
2024-01-01 08:00:00,W01,R-A,120.5,45.2,clear,0,15.3,12.4
2024-01-01 09:00:00,W01,R-A,138.7,48.1,cloudy,0,15.8,12.4
...
```

### 数据预处理流程

```
原始数据 → 缺失值处理 → 异常值检测 → 特征工程 → 数据划分 → 归一化 → 模型输入
```

```bash
# 数据预处理（运行脚本）
python preprocessing/data_loader.py --input data/raw/logistics.csv --output data/processed/
```

---

## 🚀 快速开始

### 1. 数据准备

```bash
# 下载示例数据集
python data/download_data.py --dataset logistics_delivery_time

# 运行预处理
python -m preprocessing.data_loader
```

### 2. 模型训练

```bash
# 训练 LSTM 模型（默认配置）
python training/trainer.py --model lstm --epochs 100 --batch_size 64

# 训练 GRU 模型
python training/trainer.py --model gru --epochs 100 --batch_size 64

# 训练 TCN 模型
python training/trainer.py --model tcn --epochs 100 --batch_size 64

# 超参数自动搜索
python training/hyperopt.py --model lstm --trials 50
```

### 3. 模型评估

```bash
# 运行全部模型对比实验
python experiments/exp_model_compare.py

# 计算开销对比实验
python experiments/exp_compute_cost.py

# 消融实验
python experiments/exp_ablation.py

# 特征重要性分析
python experiments/exp_feature_importance.py
```

### 4. 路径优化（融入预测）

```bash
# 静态路径优化（基于真实值）
python optimization/dijkstra.py --mode static

# 动态路径优化（基于预测值）
python optimization/dynamic_route.py --mode dynamic --forecast_horizon 4

# 遗传算法路径优化
python optimization/genetic_algorithm.py --population 100 --generations 200
```

### 5. 可视化结果

```bash
# 绘制预测曲线对比图
python evaluation/visualizer.py --type prediction_curves

# 绘制模型性能雷达图
python evaluation/visualizer.py --type metrics_radar

# 绘制路径优化结果地图
python evaluation/visualizer.py --type route_map
```

---

## 📈 模型介绍

### 核心模型

| 模型 | 论文/来源 | 适用场景 | 计算开销 |
|------|----------|----------|----------|
| **LSTM** | Hochreiter & Schmidhuber, 1997 | 长距离依赖时序 | ⭐⭐⭐ |
| **GRU** | Cho et al., 2014 | 资源受限场景 | ⭐⭐ |
| **TCN** | Bai et al., 2018 | 并行化训练，高效率 | ⭐⭐⭐⭐ |
| **Transformer (Time)** | Wu et al., 2020 | 多变量全局依赖 | ⭐⭐⭐⭐⭐ |
| **Informer** | Zhou et al., 2021 | 超长序列预测 | ⭐⭐⭐⭐⭐ |

### 基线模型

| 模型 | 类型 | 特点 |
|------|------|------|
| ARIMA | 统计方法 | 可解释性强，需人工调参 |
| Prophet | 统计+ML混合 | 擅长节假日效应建模 |
| XGBoost | 梯度提升树 | 特征工程友好，训练快 |
| LightGBM | 梯度提升树 | 大规模数据处理 |

---

## 📉 评估指标

| 指标 | 全称 | 说明 |
|------|------|------|
| **MAE** | Mean Absolute Error | 平均绝对误差 |
| **MSE** | Mean Squared Error | 均方误差 |
| **RMSE** | Root Mean Squared Error | 均方根误差 |
| **MAPE** | Mean Absolute Percentage Error | 平均绝对百分比误差 |
| **SMAPE** | Symmetric MAPE | 对称MAPE |
| **R²** | R-squared | 决定系数 |
| **Training Time** | 训练耗时 | 单轮训练时间 |
| **Inference Time** | 推理耗时 | 单步预测时间 |

---

## 🧪 实验设计

### 对比实验

1. **精度对比**：在相同测试集下，对比各模型的 MAE、RMSE、MAPE 等指标
2. **不同预测步长**：1步（1小时）、4步（4小时）、12步（12小时）、24步（1天）
3. **不同数据集规模**：小样本 vs. 大规模数据
4. **计算开销分析**：训练时间、推理时间、GPU显存占用、参数量

### 消融实验

- 移除时间特征（weekday, hour）的精度变化
- 移除外部特征（天气、节假日）的精度变化
- 不同序列长度（12、24、48、72）对精度的影响
- 注意力机制的有效性验证（TCN vs. TCN-Attn）

### 路径优化效果验证

- 预测精度提升 → 路径重规划频率降低 → 总体配送成本下降

---

## 📝 论文结构（参考）

```
第1章  绪论
  1.1  研究背景与意义
  1.2  国内外研究现状
  1.3  研究内容与创新点
  1.4  论文组织结构

第2章  相关技术与理论基础
  2.1  时序预测方法概述
  2.2  深度学习基础（LSTM、GRU、TCN、Transformer）
  2.3  路径优化算法概述
  2.4  本章小结

第3章  数据预处理与特征工程
  3.1  数据来源与描述
  3.2  数据预处理流程
  3.3  特征工程设计
  3.4  数据集划分策略
  3.5  本章小结

第4章  基于深度学习的物流时序预测模型
  4.1  问题定义
  4.2  模型架构设计
  4.3  训练策略与优化
  4.4  实验设计与参数设置
  4.5  实验结果与分析
  4.6  计算开销分析
  4.7  本章小结

第5章  预测驱动的动态路径优化
  5.1  问题建模
  5.2  动态路径优化算法
  5.3  仿真实验与结果分析
  5.4  本章小结

第6章  总结与展望
  6.1  主要工作总结
  6.2  研究局限性
  6.3  未来研究方向
```

---

## 🔍 常见问题

### Q: GPU 不可用怎么办？
```python
# 修改 config.py 中的设备配置
device = 'cuda'  # 改为 'cpu'
```

### Q: 训练时显存不足？
```bash
# 减小批量大小
python training/trainer.py --model lstm --batch_size 16
```

### Q: 数据量太大训练太慢？
```bash
# 使用 TCN（并行计算）或减小序列长度
python training/trainer.py --model tcn --seq_len 24
```

---

## 📚 参考文献

1. Hochreiter, S., & Schmidhuber, J. (1997). Long Short-Term Memory. *Neural Computation*, 9(8), 1735–1780.
2. Bai, S., Kolter, J. Z., & Koltun, V. (2018). An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling.
3. Zhou, H., et al. (2021). Informer: Beyond Efficient Transformer for Long Sequence Time-Series Forecasting. *AAAI*.
4. Taylor, S. J., & Letham, B. (2018). Forecasting at Scale. *The American Statistician*, 72(1), 37–45.
5. Chen, T., & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. *KDD*.

---

## 📄 许可证

本项目仅供学术研究使用，如需引用请联系作者。

---

*Last updated: 2026-03-25*
