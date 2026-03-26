# 物流时间序列预测项目 - 项目文档

## 📖 文档导航

- **[快速开始](./QUICKSTART.md)** - 5分钟快速入门
- **[详细README](./README.md)** - 完整项目文档
- **[Jupyter教程](./notebooks/logistics_forecasting_tutorial.ipynb)** - 交互式学习

## 🎯 项目概述

这是一个完整的基于深度学习的物流时间序列预测项目，包括：

✅ **6种深度学习模型实现**
- LSTM (长短期记忆)
- 双向LSTM
- GRU (门控递归单元)
- CNN-LSTM (混合架构)
- Attention LSTM (注意力机制)
- Transformer (自注意力架构)

✅ **完整的数据处理流程**
- 缺失值处理
- 异常值检测
- 数据标准化
- 时间序列序列化
- 智能数据分割

✅ **专业的训练框架**
- 早期停止机制
- 学习率动态调整
- 模型检查点保存
- TensorBoard可视化

✅ **丰富的评估指标**
- MAE (平均绝对误差)
- RMSE (均方根误差)
- MAPE (平均百分比误差)
- R² (决定系数)

✅ **强大的预测工具**
- 单步和多步预测
- 置信区间估计
- 滚动预测
- 蒙特卡洛不确定性量化

✅ **交互式Jupyter笔记本**
- 完整的工作流演示
- 丰富的可视化结果
- 实战案例展示

## 📁 项目架构

```
logistics_forecasting/
├── src/                           # 核心源代码模块
│   ├── __init__.py
│   ├── data_preprocessing.py       # 数据处理器
│   ├── models.py                   # 模型定义
│   ├── trainer.py                  # 训练器
│   ├── evaluator.py                # 评估器
│   └── predictor.py                # 预测器
├── configs/
│   └── config.py                   # 项目配置
├── notebooks/
│   └── logistics_forecasting_tutorial.ipynb
├── data/                           # 数据目录
├── checkpoints/                    # 模型检查点
├── models/                         # 保存的模型
├── logs/                          # 训练日志
├── results/                       # 结果输出
├── generate_data.py               # 数据生成
├── train.py                       # 主训练脚本
├── requirements.txt               # 依赖列表
├── README.md                      # 详细文档
├── QUICKSTART.md                  # 快速指南
└── __init__.py
```

## 🚀 快速开始

```bash
# 1. 安装依赖
pip install -r logistics_forecasting/requirements.txt

# 2. 生成样本数据
python logistics_forecasting/generate_data.py

# 3. 训练模型
python logistics_forecasting/train.py

# 4. 在Jupyter中探索
jupyter notebook logistics_forecasting/notebooks/logistics_forecasting_tutorial.ipynb
```

## 💡 核心特性

### 1. 灵活的模型选择

```python
from logistics_forecasting.src.models import create_model

model = create_model(model_type='lstm', sequence_length=24)
```

### 2. 完整的数据处理

```python
from logistics_forecasting.src.data_preprocessing import LogisticsDataPreprocessor

preprocessor = LogisticsDataPreprocessor()
X_train, X_val, X_test, y_train, y_val, y_test = preprocessor.process_pipeline('data.csv')
```

### 3. 便捷的模型训练

```python
from logistics_forecasting.src.trainer import ModelTrainer

trainer = ModelTrainer(model)
history = trainer.train(X_train, y_train, X_val, y_val)
```

### 4. 全面的模型评估

```python
from logistics_forecasting.src.evaluator import ModelEvaluator

metrics = ModelEvaluator.get_all_metrics(y_test, predictions)
ModelEvaluator.plot_predictions(y_test, predictions)
```

### 5. 智能预测工具

```python
from logistics_forecasting.src.predictor import TimeSeriesPredictor

predictor = TimeSeriesPredictor(model, scaler=preprocessor.scaler)
future_pred = predictor.predict_next(X, steps=12)
lower, upper = predictor.get_prediction_interval(future_pred)
```

## 📊 应用场景

### 物流配送量预测
预测未来某个时间段的配送单量，用于：
- 配送员班次安排
- 车队规模规划
- 仓储容量评估
- 成本预算制定

### 库存管理
根据预测的出库量：
- 制定采购计划
- 优化库存水位
- 减少过期积压

### 成本分析
基于流量预测：
- 计算运营成本
- 评估利润边际
- 实现动态定价

### 异常检测
监测预测误差：
- 识别异常流量
- 发现系统故障
- 预警潜在风险

## 🔧 技术栈

- **深度学习**: TensorFlow 2.10+, Keras
- **数据处理**: Pandas, NumPy, Scikit-learn
- **可视化**: Matplotlib, Seaborn
- **Notebook**: Jupyter
- **其他**: SciPy

## 📈 预期性能

在标准物流数据上：
- **MAE**: 5-15件/小时 (取决于数据特性)
- **RMSE**: 8-20件/小时
- **MAPE**: 3-8%
- **R²**: 0.85-0.95

## 🎓 学习资源

1. **基础概念**
   - LSTM vs GRU
   - 时间序列特性
   - 评估指标含义

2. **高级主题**
   - 注意力机制
   - Transformer架构
   - 不确定性量化

3. **实战应用**
   - 特征工程
   - 超参数调优
   - 模型部署

## ⚙️ 配置调整

编辑 `configs/config.py` 可调整：

```python
# 数据配置
SEQUENCE_LENGTH = 24           # 输入序列长度
TRAIN_RATIO = 0.7            # 训练集比例
SCALER_TYPE = 'minmax'       # 缩放方式

# 模型配置
MODEL_TYPE = 'lstm'          # 模型类型
LSTM_UNITS = 64              # LSTM单元数
LSTM_DROPOUT = 0.2           # Dropout比率

# 训练配置
EPOCHS = 100                 # 训练轮数
BATCH_SIZE = 32              # 批大小
EARLY_STOPPING_PATIENCE = 20 # 早停耐心值
```

## 📝 输出结果

训练完成后生成：

**模型文件**
- `logistics_lstm.h5` - TensorFlow/Keras格式模型
- `logistics_lstm` - 目录格式保存的模型

**日志文件**
- `training_report.txt` - 训练报告
- `logistics_lstm_history.json` - 训练历史
- TensorBoard日志

**可视化结果**
- 训练曲线
- 预测对比图
- 散点图（预测 vs 真实）
- 残差分析
- 误差分布
- 模型对比
- 未来预测

## 🐛 故障排除

**问题**: 模型训练缓慢
**解决方案**: 
- 减少Batch Size
- 使用GPU
- 缩短序列长度
- 减少模型参数

**问题**: 预测精度低
**解决方案**:
- 增加训练数据
- 进行特征工程
- 调整超参数
- 尝试不同模型

**问题**: 内存不足
**解决方案**:
- 减少Batch Size
- 减少模型规模
- 使用数据生成器

## 🌟 最佳实践

1. **数据质量第一**: 好的数据比好的模型更重要
2. **特征工程**: 合理的特征设计能显著提升性能
3. **交叉验证**: 多次运行评估模型稳定性
4. **超参数调优**: 系统性地搜索最优参数
5. **模型监控**: 定期在新数据上评估模型性能

## 📞 支持和反馈

- 查看Jupyter笔记本了解实际应用
- 查看README.md获取更多信息
- 检查代码注释了解实现细节

---

**版本**: 1.0.0  
**更新**: 2024年  
**许可证**: MIT
