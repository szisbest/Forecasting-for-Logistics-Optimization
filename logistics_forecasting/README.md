# 物流时间序列预测项目

该项目提供了一个完整的基于深度学习的时间序列预测解决方案，专门应用于物流场景（如配送量预测）。

## 项目特点

- **多种深度学习模型**: LSTM、双向LSTM、CNN-LSTM、GRU、带注意力机制的LSTM、Transformer
- **完整的数据处理流程**: 缺失值处理、异常值检测、数据归一化、序列化
- **灵活的训练框架**: 支持自定义超参数、早期停止、学习率动态调整
- **丰富的评估指标**: MSE、MAE、RMSE、MAPE、R²
- **可视化工具**: 预测结果、残差分析、训练过程动态显示

## 项目结构

```
logistics_forecasting/
├── src/                          # 源代码目录
│   ├── data_preprocessing.py      # 数据预处理模块
│   ├── models.py                  # 深度学习模型定义
│   ├── trainer.py                 # 模型训练模块
│   ├── evaluator.py               # 模型评估模块
│   └── predictor.py               # 预测模块
├── configs/
│   └── config.py                  # 项目配置文件
├── data/
│   └── logistics_data.csv         # 训练数据
├── checkpoints/                   # 模型检查点
├── models/                        # 保存的模型
├── logs/                          # 训练日志
├── results/                       # 结果输出
├── generate_data.py               # 数据生成脚本
├── train.py                       # 主训练脚本
└── notebooks/
    └── logistics_forecasting_tutorial.ipynb  # 完整教程
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r logistics_forecasting/requirements.txt
```

### 2. 生成示例数据

```bash
python logistics_forecasting/generate_data.py
```

这将生成90天的模拟物流数据，包含趋势、周期性和噪声。

### 3. 训练模型

```bash
python logistics_forecasting/train.py
```

### 4. 在Jupyter中使用

详见 `notebooks/logistics_forecasting_tutorial.ipynb`

## 核心模块说明

### 数据预处理 (data_preprocessing.py)

```python
from logistics_forecasting.src.data_preprocessing import LogisticsDataPreprocessor

preprocessor = LogisticsDataPreprocessor(scaler_type='minmax')
X_train, X_val, X_test, y_train, y_val, y_test = preprocessor.process_pipeline(
    filepath='data.csv',
    seq_length=24
)
```

### 模型创建 (models.py)

```python
from logistics_forecasting.src.models import create_model

model = create_model(
    model_type='lstm',  # 支持: lstm, bilstm, cnn_lstm, gru, attention_lstm, transformer
    sequence_length=24,
    n_features=1
)
```

### 模型训练 (trainer.py)

```python
from logistics_forecasting.src.trainer import ModelTrainer

trainer = ModelTrainer(model, model_name='my_model')
history = trainer.train(
    X_train=X_train, y_train=y_train,
    X_val=X_val, y_val=y_val,
    epochs=100, batch_size=32
)
```

### 模型评估 (evaluator.py)

```python
from logistics_forecasting.src.evaluator import ModelEvaluator

predictions = trainer.predict(X_test)
metrics = ModelEvaluator.get_all_metrics(y_test, predictions)

# 绘制结果
ModelEvaluator.plot_predictions(y_test, predictions, save_path='pred.png')
ModelEvaluator.plot_residuals(y_test, predictions, save_path='residuals.png')
```

### 预测 (predictor.py)

```python
from logistics_forecasting.src.predictor import TimeSeriesPredictor

predictor = TimeSeriesPredictor(model, scaler=preprocessor.scaler)

# 预测未来12小时
future_pred = predictor.predict_next(X_test, steps=12)

# 滚动预测
rolling_pred = predictor.rolling_forecast(X_test[0], n_steps=24)

# 置信区间
lower, upper = predictor.get_prediction_interval(future_pred, confidence=0.95)
```

## 物流应用场景

该项目可应用于以下物流场景：

1. **配送量预测**: 预测未来时间段的配送单量，优化配送员调度
2. **仓库货量预测**: 预测仓库入库/出库量，管理库存
3. **车队运力预测**: 预测所需车辆数量，优化车队调度
4. **成本预测**: 根据货量预测燃油成本、人工成本等
5. **异常检测**: 检测配送量异常，发现潜在问题

## 超参数调整建议

### 数据配置
- `SEQUENCE_LENGTH`: 根据数据周期调整，物流数据通常为24-48小时
- 缺失值处理方法: 物流数据连续采集，一般使用 `interpolate`

### 模型配置
- LSTM单元数: 根据数据复杂度调整（64-256）
- 特征数: 支持多特征预测，如温度、路况等

### 训练配置
- `BATCH_SIZE`: 32-64通常效果较好
- `EARLY_STOPPING_PATIENCE`: 20-30轮

## 常见问题

**Q: 模型过拟合怎么办?**
A: 增加Dropout比率、减少模型参数、增加L1/L2正则化

**Q: 预测精度不够高?**
A: 尝试不同的模型类型、调整超参数、增加训练数据

**Q: 如何处理周期性数据?**
A: 使用季节性分解、特征工程（如小时、日期特征）、或SARIMA模型

## 参考资源

- [TensorFlow官方文档](https://www.tensorflow.org/)
- [时间序列预测最佳实践](https://github.com/tensorflow/docs/blob/master/site/en/guide/structured_data.md)
- [LSTM论文](https://colah.github.io/posts/2015-08-Understanding-LSTMs/)

## 许可证

MIT License
