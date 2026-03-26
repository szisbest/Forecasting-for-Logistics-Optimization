"""
模型训练模块：包含训练、验证和模型保存功能
"""
import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import (
    EarlyStopping, ReduceLROnPlateau, ModelCheckpoint, TensorBoard
)
from pathlib import Path
import logging
import json
from datetime import datetime

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelTrainer:
    """模型训练器"""
    
    def __init__(self, model, model_name: str = 'logistics_forecaster'):
        """
        初始化模型训练器
        
        Args:
            model: Keras模型
            model_name: 模型名称
        """
        self.model = model
        self.model_name = model_name
        self.history = None
        self.training_timestamp = None
    
    def get_callbacks(self, checkpoint_dir: str = './checkpoints', 
                     early_stopping_patience: int = 20) -> list:
        """
        获取训练回调函数
        
        Args:
            checkpoint_dir: 模型检查点目录
            early_stopping_patience: 早期停止耐心值
            
        Returns:
            回调函数列表
        """
        Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
        Path('./logs').mkdir(parents=True, exist_ok=True)
        
        callbacks = [
            EarlyStopping(
                monitor='val_loss',
                patience=early_stopping_patience,
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=10,
                min_lr=1e-6,
                verbose=1
            ),
            ModelCheckpoint(
                filepath=f'{checkpoint_dir}/{self.model_name}_best.h5',
                monitor='val_loss',
                save_best_only=True,
                verbose=1
            ),
            TensorBoard(
                log_dir='./logs',
                histogram_freq=1
            )
        ]
        
        return callbacks
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray,
              X_val: np.ndarray, y_val: np.ndarray,
              epochs: int = 100, batch_size: int = 32,
              checkpoint_dir: str = './checkpoints') -> dict:
        """
        训练模型
        
        Args:
            X_train: 训练集输入特征
            y_train: 训练集目标值
            X_val: 验证集输入特征
            y_val: 验证集目标值
            epochs: 训练轮数
            batch_size: 批大小
            checkpoint_dir: 模型检查点目录
            
        Returns:
            训练历史字典
        """
        logger.info(f"开始训练模型: {self.model_name}")
        logger.info(f"训练集形状: {X_train.shape}, 验证集形状: {X_val.shape}")
        
        self.training_timestamp = datetime.now().isoformat()
        
        callbacks = self.get_callbacks(checkpoint_dir)
        
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        logger.info("模型训练完成")
        return self.history.history
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> dict:
        """
        评估模型
        
        Args:
            X_test: 测试集输入特征
            y_test: 测试集目标值
            
        Returns:
            评估结果字典
        """
        logger.info("评估模型...")
        
        results = self.model.evaluate(X_test, y_test, verbose=0)
        
        evaluation = {
            'test_loss': float(results[0]),
            'test_mae': float(results[1])
        }
        
        logger.info(f"测试损失: {evaluation['test_loss']:.6f}, " +
                   f"测试MAE: {evaluation['test_mae']:.6f}")
        
        return evaluation
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        进行预测
        
        Args:
            X: 输入特征
            
        Returns:
            预测结果
        """
        predictions = self.model.predict(X, verbose=0)
        return predictions
    
    def save_model(self, save_dir: str = './models', format_type: str = 'h5') -> str:
        """
        保存模型
        
        Args:
            save_dir: 保存目录
            format_type: 保存格式 ('h5' 或 'tf')
            
        Returns:
            保存路径
        """
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        
        if format_type == 'h5':
            save_path = f'{save_dir}/{self.model_name}.h5'
            self.model.save(save_path)
        elif format_type == 'tf':
            save_path = f'{save_dir}/{self.model_name}'
            self.model.save(save_path)
        else:
            raise ValueError(f"Unknown format type: {format_type}")
        
        logger.info(f"模型已保存到: {save_path}")
        return save_path
    
    def save_training_history(self, save_dir: str = './logs') -> str:
        """
        保存训练历史
        
        Args:
            save_dir: 保存目录
            
        Returns:
            保存路径
        """
        if self.history is None:
            logger.warning("没有训练历史可保存")
            return None
        
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        
        history_dict = {
            'timestamp': self.training_timestamp,
            'model_name': self.model_name,
            'history': self.history.history
        }
        
        save_path = f'{save_dir}/{self.model_name}_history.json'
        with open(save_path, 'w') as f:
            json.dump(history_dict, f, indent=2)
        
        logger.info(f"训练历史已保存到: {save_path}")
        return save_path
    
    def load_model(self, model_path: str):
        """
        加载预训练模型
        
        Args:
            model_path: 模型路径
        """
        self.model = tf.keras.models.load_model(model_path)
        logger.info(f"模型已从 {model_path} 加载")
    
    def get_model_summary(self) -> str:
        """
        获取模型摘要
        
        Returns:
            模型摘要字符串
        """
        summary = []
        self.model.summary(print_fn=lambda x: summary.append(x))
        return '\n'.join(summary)
