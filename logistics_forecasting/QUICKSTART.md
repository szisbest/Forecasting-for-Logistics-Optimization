# 快速入门指南

这是一个完整的基于深度学习的物流时间序列预测项目，包含LSTM、GRU、CNN-LSTM等多种模型。

## ⚡ 5分钟快速开始

### 1. 安装依赖

```bash
cd /workspaces/codespaces-jupyter
pip install -r logistics_forecasting/requirements.txt
```

### 2. 生成示例数据

```bash
python logistics_forecasting/generate_data.py
```

这会生成90天的模拟物流配送数据，包含：
- 趋势成分（长期上升）
- 每日周期（高峰低谷）
- 每周周期（周末差异）
- 随机噪声和异常值

### 3. 训练模型

```bash
python logistics_forecasting/train.py
```

模型将自动：
- 加载和预处理数据
- 构建LSTM模型
- 训练100个epoch
- 保存最佳模型
- 生成详细报告

### 4. 在Jupyter中使用

```bash
jupyter notebook logistics_forecasting/notebooks/logistics_forecasting_tutorial.ipynb
```

打开笔记本后，运行所有单元格查看完整的工作流程。

## 📊 项目结构

```
logistics_forecasting/
├── src/                           # 核心源代码
│   ├── data_preprocessing.py       # 数据处理
│   ├── models.py                   # 6种深度学习模型
│   ├── trainer.py                  # 训练器
│   ├── evaluator.py                # 评估和可视化
│   └── predictor.py                # 预测和预测区间
├── configs/
│   └── config.py                   # 可配置的超参数
├── data/
│   └── logistics_data.csv          # 训练数据（自动生成）
├── notebooks/
│   └── logistics_forecasting_tutorial.ipynb  # 完整教程
├── checkpoints/                    # 训练检查点
├── models/                         # 保存的模型
├── logs/                          # 日志和历史记录
├── results/                       # 输出结果
├── generate_data.py               # 数据生成脚本
├── train.py                       # 主训练脚本
└── README.md                      # 详细文档
```

## 🎯 支持的模型

| 模型 | 优点 | 缺点 | 适用场景 |
|------|------|------|---------|
| **LSTM** | 性能稳定，通用 | 计算慢 | 大多数时间序列 |
| **GRU** | 参数少，训练快 | 表达能力弱 | 数据有限情况 |
| **CNN-LSTM** | 特征提取强 | 参数多 | 有空间模式数据 |
| **双向LSTM** | 双向信息 | 需要完整序列 | 离线预测 |
| **Attention+LSTM** | 注意力机制 | 复杂度高 | 长序列 |
| **Transformer** | 并行化强 | 需要大数据 | 大规模数据 |

## 🔧 常见用法

### 使用不同的模型

```python
from logistics_forecasting.src.models import create_model

# 支持: 'lstm', 'bilstm', 'cnn_lstm', 'gru', 'attention_lstm', 'transformer'
model = create_model('bilstm', sequence_length=24)
```

### 自定义数据处理

```python
from logistics_forecasting.src.data_preprocessing import LogisticsDataPreprocessor

preprocessor = LogisticsDataPreprocessor(scaler_type='standard')
X_train, X_val, X_test, y_train, y_val, y_test = preprocessor.process_pipeline(
    filepath='your_data.csv',
    seq_length=48,  # 定制序列长度
    train_ratio=0.8
)
```

### 评估和可视化

```python
from logistics_forecasting.src.evaluator import ModelEvaluator

# 计算所有评估指标
metrics = ModelEvaluator.get_all_metrics(y_test, predictions)

# 绘制结果
ModelEvaluator.plot_predictions(y_test, predictions, save_path='pred.png')
ModelEvaluator.plot_residuals(y_test, predictions, save_path='residuals.png')
```

### 进行预测和置信区间

```python
from logistics_forecasting.src.predictor import TimeSeriesPredictor

predictor = TimeSeriesPredictor(model, scaler=preprocessor.scaler)

# 预测未来12步
future_pred = predictor.predict_next(X_test, steps=12)

# 获取置信区间（95%）
lower, upper = predictor.get_prediction_interval(future_pred, confidence=0.95)
```

## 📈 物流应用案例

### 1. 配送员调度

```
预测配送量 → 评估所需人力 → 生成班次安排 → 优化成本
```

### 2. 车队管理

```
预测配送量 → 评估容量需求 → 计划车队调度 → 最优路线
```

### 3. 库存管理

```
预测出库量 → 计算库存需求 → 安排采购计划 → 减少积压
```

### 4. 成本预测

```
预测物流量 → 计算运营成本 → 评估利润边际 → 动态定价
```

## ✅ 输出文件

运行训练后会生成：

```
logistics_forecasting/
├── checkpoints/
│   └── logistics_lstm_best.h5         # 最佳模型检查点
├── models/
│   └── logistics_lstm.h5              # 最终保存的模型
├── logs/
│   ├── logistics_lstm_history.json    # 训练历史
│   ├── project_summary.txt            # 项目总结
│   ├── training_report.txt            # 训练报告
│   └── events.out.tfevents.*          # TensorBoard日志
└── results/
    ├── training_history.png           # 训练曲线
    ├── predictions_comparison.png     # 预测对比
    ├── scatter_plot.png               # 预测vs真实
    ├── residuals.png                  # 残差分析
    ├── error_distribution.png         # 误差分布
    ├── model_comparison.png           # 模型对比
    └── future_forecast.png            # 未来预测
```

## 🚀 性能提升建议

1. **数据不足**: 使用数据增强或迁移学习
2. **过拟合**: 增加Dropout、L1/L2正则化或早期停止
3. **欠拟合**: 增加模型复杂度或训练轮数
4. **预测不准**: 
   - 调整序列长度
   - 加入更多特征（时间特征、外部特征等）
   - 尝试不同的模型架构

## 📚 参考资源

- [TensorFlow时间序列指南](https://www.tensorflow.org/tutorials/structured_data/time_series)
- [LSTM理论详解](https://colah.github.io/posts/2015-08-Understanding-LSTMs/)
- [时间序列预测最佳实践](https://github.com/iceychris/TimeSeries-Tools)

## ❓ 常见问题

**Q: 模型训练很慢怎么办？**
A: 减少Batch Size、使用GPU、减少序列长度

**Q: 预测精度不够高？**
A: 增加训练数据、特征工程、尝试其他模型

**Q: 如何处理实时数据？**
A: 使用滚动预测，每次新数据到达时更新窗口

## 📞 技术支持

如有问题，可以：
1. 查看项目README.md了解详细说明
2. 查看Jupyter笔记本了解实际应用
3. 检查logs目录中的错误日志

**祝你使用愉快！** 🎉
