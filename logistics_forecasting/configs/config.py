"""
配置文件：项目的超参数和配置
"""


class DataConfig:
    """数据配置"""
    # 文件路径
    DATA_PATH = './logistics_forecasting/data/logistics_data.csv'
    CHECKPOINT_DIR = './logistics_forecasting/checkpoints'
    MODEL_DIR = './logistics_forecasting/models'
    LOGS_DIR = './logistics_forecasting/logs'
    RESULTS_DIR = './logistics_forecasting/results'
    
    # 数据处理参数
    SEQUENCE_LENGTH = 24  # 24小时历史数据
    TRAIN_RATIO = 0.7
    VAL_RATIO = 0.15
    TEST_RATIO = 0.15
    
    # 缺失值处理
    MISSING_VALUE_METHOD = 'interpolate'  # 'interpolate', 'forward_fill', 'drop'
    
    # 异常值处理
    OUTLIER_METHOD = 'iqr'  # 'iqr', 'zscore'
    OUTLIER_THRESHOLD = 3.0
    
    # 归一化方式
    SCALER_TYPE = 'minmax'  # 'minmax', 'standard'


class ModelConfig:
    """模型配置"""
    # 模型类型
    MODEL_TYPE = 'lstm'  # 'lstm', 'bilstm', 'cnn_lstm', 'gru', 'attention_lstm', 'transformer'
    
    # LSTM配置
    LSTM_UNITS = 64
    LSTM_DROPOUT = 0.2
    
    # CNN-LSTM配置
    CNN_FILTERS = 64
    CNN_DROPOUT = 0.2
    
    # 通用配置
    N_FEATURES = 1
    LEARNING_RATE = 0.001
    OPTIMIZER = 'adam'
    LOSS = 'mse'
    METRICS = ['mae']


class TrainingConfig:
    """训练配置"""
    # 训练参数
    EPOCHS = 100
    BATCH_SIZE = 32
    VALIDATION_SPLIT = 0.1
    
    # 回调函数参数
    EARLY_STOPPING_PATIENCE = 20
    REDUCE_LR_FACTOR = 0.5
    REDUCE_LR_PATIENCE = 10
    
    # 随机种子
    RANDOM_SEED = 42


class PredictionConfig:
    """预测配置"""
    # 预测参数
    PREDICTION_STEPS = 12  # 预测未来12小时
    ROLLING_WINDOW_SIZE = 24
    
    # 置信区间
    CONFIDENCE_LEVEL = 0.95
    
    # 蒙特卡洛方法
    MC_ITERATIONS = 100


# 创建全局配置对象
data_config = DataConfig()
model_config = ModelConfig()
training_config = TrainingConfig()
prediction_config = PredictionConfig()
