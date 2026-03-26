"""
深度学习模型定义：包含LSTM、GRU和CNN-LSTM等模型
"""
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Sequential, Model
from tensorflow.keras.layers import (
    LSTM, GRU, Dense, Dropout, Conv1D, MaxPooling1D,
    Bidirectional, TimeDistributed, Flatten, Input, Concatenate,
    BatchNormalization, RepeatVector, Attention
)
from tensorflow.keras.optimizers import Adam
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class LSTMForecaster:
    """LSTM时间序列预测模型"""
    
    def __init__(self, sequence_length: int, n_features: int = 1):
        """
        初始化LSTM模型
        
        Args:
            sequence_length: 输入序列长度
            n_features: 输入特征数
        """
        self.sequence_length = sequence_length
        self.n_features = n_features
        self.model = None
    
    def build(self, lstm_units: int = 64, dropout_rate: float = 0.2) -> Model:
        """
        构建LSTM模型
        
        Args:
            lstm_units: LSTM单元数
            dropout_rate: Dropout比率
            
        Returns:
            编译后的Keras模型
        """
        model = Sequential([
            LSTM(lstm_units, activation='relu', return_sequences=True,
                 input_shape=(self.sequence_length, self.n_features)),
            Dropout(dropout_rate),
            LSTM(lstm_units // 2, activation='relu'),
            Dropout(dropout_rate),
            Dense(32, activation='relu'),
            Dense(1)
        ])
        
        model.compile(optimizer=Adam(learning_rate=0.001), loss='mse', metrics=['mae'])
        self.model = model
        logger.info("LSTM模型构建完成")
        return model
    
    def get_model(self) -> Model:
        """获取模型"""
        if self.model is None:
            self.build()
        return self.model


class BidirectionalLSTM:
    """双向LSTM时间序列预测模型"""
    
    def __init__(self, sequence_length: int, n_features: int = 1):
        """
        初始化双向LSTM模型
        
        Args:
            sequence_length: 输入序列长度
            n_features: 输入特征数
        """
        self.sequence_length = sequence_length
        self.n_features = n_features
        self.model = None
    
    def build(self, lstm_units: int = 64, dropout_rate: float = 0.2) -> Model:
        """
        构建双向LSTM模型
        
        Args:
            lstm_units: LSTM单元数
            dropout_rate: Dropout比率
            
        Returns:
            编译后的Keras模型
        """
        model = Sequential([
            Bidirectional(LSTM(lstm_units, activation='relu', 
                             return_sequences=True),
                         input_shape=(self.sequence_length, self.n_features)),
            Dropout(dropout_rate),
            Bidirectional(LSTM(lstm_units // 2, activation='relu')),
            Dropout(dropout_rate),
            Dense(32, activation='relu'),
            Dense(1)
        ])
        
        model.compile(optimizer=Adam(learning_rate=0.001), loss='mse', metrics=['mae'])
        self.model = model
        logger.info("双向LSTM模型构建完成")
        return model
    
    def get_model(self) -> Model:
        """获取模型"""
        if self.model is None:
            self.build()
        return self.model


class CNNLSTMForecaster:
    """CNN-LSTM混合模型"""
    
    def __init__(self, sequence_length: int, n_features: int = 1):
        """
        初始化CNN-LSTM模型
        
        Args:
            sequence_length: 输入序列长度
            n_features: 输入特征数
        """
        self.sequence_length = sequence_length
        self.n_features = n_features
        self.model = None
    
    def build(self, cnn_filters: int = 64, lstm_units: int = 64, 
              dropout_rate: float = 0.2) -> Model:
        """
        构建CNN-LSTM混合模型
        
        Args:
            cnn_filters: CNN过滤器数
            lstm_units: LSTM单元数
            dropout_rate: Dropout比率
            
        Returns:
            编译后的Keras模型
        """
        model = Sequential([
            Conv1D(filters=cnn_filters, kernel_size=3, activation='relu',
                   input_shape=(self.sequence_length, self.n_features)),
            MaxPooling1D(pool_size=2),
            Dropout(dropout_rate),
            Conv1D(filters=cnn_filters // 2, kernel_size=3, activation='relu'),
            MaxPooling1D(pool_size=2),
            LSTM(lstm_units, activation='relu', return_sequences=True),
            Dropout(dropout_rate),
            LSTM(lstm_units // 2, activation='relu'),
            Dropout(dropout_rate),
            Dense(32, activation='relu'),
            Dense(1)
        ])
        
        model.compile(optimizer=Adam(learning_rate=0.001), loss='mse', metrics=['mae'])
        self.model = model
        logger.info("CNN-LSTM混合模型构建完成")
        return model
    
    def get_model(self) -> Model:
        """获取模型"""
        if self.model is None:
            self.build()
        return self.model


class GRUForecaster:
    """GRU时间序列预测模型"""
    
    def __init__(self, sequence_length: int, n_features: int = 1):
        """
        初始化GRU模型
        
        Args:
            sequence_length: 输入序列长度
            n_features: 输入特征数
        """
        self.sequence_length = sequence_length
        self.n_features = n_features
        self.model = None
    
    def build(self, gru_units: int = 64, dropout_rate: float = 0.2) -> Model:
        """
        构建GRU模型
        
        Args:
            gru_units: GRU单元数
            dropout_rate: Dropout比率
            
        Returns:
            编译后的Keras模型
        """
        model = Sequential([
            GRU(gru_units, activation='relu', return_sequences=True,
                input_shape=(self.sequence_length, self.n_features)),
            Dropout(dropout_rate),
            GRU(gru_units // 2, activation='relu'),
            Dropout(dropout_rate),
            Dense(32, activation='relu'),
            Dense(1)
        ])
        
        model.compile(optimizer=Adam(learning_rate=0.001), loss='mse', metrics=['mae'])
        self.model = model
        logger.info("GRU模型构建完成")
        return model
    
    def get_model(self) -> Model:
        """获取模型"""
        if self.model is None:
            self.build()
        return self.model


class AttentionLSTMForecaster:
    """带注意力机制的LSTM模型"""
    
    def __init__(self, sequence_length: int, n_features: int = 1):
        """
        初始化带注意力机制的LSTM模型
        
        Args:
            sequence_length: 输入序列长度
            n_features: 输入特征数
        """
        self.sequence_length = sequence_length
        self.n_features = n_features
        self.model = None
    
    def build(self, lstm_units: int = 64, dropout_rate: float = 0.2) -> Model:
        """
        构建带注意力机制的LSTM模型
        
        Args:
            lstm_units: LSTM单元数
            dropout_rate: Dropout比率
            
        Returns:
            编译后的Keras模型
        """
        inputs = Input(shape=(self.sequence_length, self.n_features))
        
        # LSTM层
        lstm_out = LSTM(lstm_units, activation='relu', return_sequences=True)(inputs)
        lstm_out = Dropout(dropout_rate)(lstm_out)
        
        # 注意力层
        attention = Attention()([lstm_out, lstm_out])
        
        # 第二层LSTM
        lstm_out2 = LSTM(lstm_units // 2, activation='relu')(attention)
        lstm_out2 = Dropout(dropout_rate)(lstm_out2)
        
        # 全连接层
        dense1 = Dense(32, activation='relu')(lstm_out2)
        output = Dense(1)(dense1)
        
        model = Model(inputs=inputs, outputs=output)
        model.compile(optimizer=Adam(learning_rate=0.001), loss='mse', metrics=['mae'])
        
        self.model = model
        logger.info("带注意力机制的LSTM模型构建完成")
        return model
    
    def get_model(self) -> Model:
        """获取模型"""
        if self.model is None:
            self.build()
        return self.model


class TransformerForecaster:
    """Transformer时间序列预测模型"""
    
    def __init__(self, sequence_length: int, n_features: int = 1):
        """
        初始化Transformer模型
        
        Args:
            sequence_length: 输入序列长度
            n_features: 输入特征数
        """
        self.sequence_length = sequence_length
        self.n_features = n_features
        self.model = None
    
    def build(self, num_heads: int = 4, ff_dim: int = 128, dropout_rate: float = 0.1) -> Model:
        """
        构建Transformer模型
        
        Args:
            num_heads: 注意力头数
            ff_dim: 前馈层维度
            dropout_rate: Dropout比率
            
        Returns:
            编译后的Keras模型
        """
        inputs = Input(shape=(self.sequence_length, self.n_features))
        
        # 多头自注意力
        attention = layers.MultiHeadAttention(
            num_heads=num_heads, key_dim=32, dropout=dropout_rate
        )(inputs, inputs)
        
        # 归一化和残差连接
        attention = layers.LayerNormalization(epsilon=1e-6)(attention + inputs)
        
        # 前馈网络
        ffn = Sequential([
            Dense(ff_dim, activation="relu"),
            Dense(self.n_features)
        ])(attention)
        
        # 归一化和残差连接
        ffn = layers.LayerNormalization(epsilon=1e-6)(ffn + attention)
        
        # 全局平均池化和全连接层
        outputs = layers.GlobalAveragePooling1D()(ffn)
        outputs = Dense(20, activation="relu")(outputs)
        outputs = Dropout(dropout_rate)(outputs)
        outputs = Dense(1)(outputs)
        
        model = Model(inputs=inputs, outputs=outputs)
        model.compile(optimizer=Adam(learning_rate=0.001), loss='mse', metrics=['mae'])
        
        self.model = model
        logger.info("Transformer模型构建完成")
        return model
    
    def get_model(self) -> Model:
        """获取模型"""
        if self.model is None:
            self.build()
        return self.model


def create_model(model_type: str, sequence_length: int, n_features: int = 1) -> Model:
    """
    工厂函数：创建指定类型的模型
    
    Args:
        model_type: 模型类型 ('lstm', 'bilstm', 'cnn_lstm', 'gru', 'attention_lstm', 'transformer')
        sequence_length: 输入序列长度
        n_features: 输入特征数
        
    Returns:
        编译后的Keras模型
    """
    models = {
        'lstm': LSTMForecaster,
        'bilstm': BidirectionalLSTM,
        'cnn_lstm': CNNLSTMForecaster,
        'gru': GRUForecaster,
        'attention_lstm': AttentionLSTMForecaster,
        'transformer': TransformerForecaster
    }
    
    if model_type not in models:
        raise ValueError(f"Unknown model type: {model_type}. Available: {list(models.keys())}")
    
    forecaster = models[model_type](sequence_length, n_features)
    model = forecaster.build()
    
    return model
