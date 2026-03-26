"""
预测模块：用于进行真实预测和滚动预测
"""
import numpy as np
import tensorflow as tf
from typing import Tuple, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TimeSeriesPredictor:
    """时间序列预测器"""
    
    def __init__(self, model: tf.keras.Model, scaler=None):
        """
        初始化预测器
        
        Args:
            model: 训练好的Keras模型
            scaler: 数据缩放器（用于反向转换）
        """
        self.model = model
        self.scaler = scaler
    
    def predict_next(self, X: np.ndarray, steps: int = 1) -> np.ndarray:
        """
        预测接下来的值
        
        Args:
            X: 输入序列，形状 (n_samples, sequence_length, n_features)
            steps: 预测步数
            
        Returns:
            预测值，形状 (n_samples, steps)
        """
        predictions = []
        
        for _ in range(steps):
            # 预测下一个值
            pred = self.model.predict(X, verbose=0)
            predictions.append(pred)
            
            # 更新X用于下一次预测
            if X.shape[2] > 1:
                # 多特征情况
                X = np.concatenate([X[:, 1:, :], pred[:, np.newaxis, :]], axis=1)
            else:
                # 单特征情况
                X = np.concatenate([X[:, 1:, :], pred[:, np.newaxis, np.newaxis]], axis=1)
        
        return np.concatenate(predictions, axis=1)
    
    def rolling_forecast(self, X_initial: np.ndarray, n_steps: int) -> np.ndarray:
        """
        滚动预测
        
        Args:
            X_initial: 初始序列，形状 (sequence_length, n_features)
            n_steps: 预测步数
            
        Returns:
            预测结果数组
        """
        predictions = []
        X = X_initial.copy()
        
        logger.info(f"开始滚动预测，预测步数: {n_steps}")
        
        for i in range(n_steps):
            # 添加批次维度
            X_batch = X[np.newaxis, :, :]
            
            # 预测
            pred = self.model.predict(X_batch, verbose=0)[0, 0]
            predictions.append(pred)
            
            # 更新X用于下一次预测
            if X.shape[1] > 1:
                # 多特征情况
                pred_array = np.random.randn(X.shape[1])
                pred_array[0] = pred
                X = np.vstack([X[1:], pred_array])
            else:
                # 单特征情况
                X = np.vstack([X[1:], [[pred]]])
        
        logger.info(f"滚动预测完成")
        return np.array(predictions)
    
    def predict_with_confidence(self, X: np.ndarray, n_iterations: int = 100) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        基于蒙特卡洛方法的预测（可选性dropout）
        
        Args:
            X: 输入序列
            n_iterations: 迭代次数
            
        Returns:
            (mean_pred, std_pred, all_preds) - 平均预测、标准差、所有预测
        """
        logger.info(f"进行蒙特卡洛预测，迭代次数: {n_iterations}")
        
        all_predictions = []
        
        for _ in range(n_iterations):
            pred = self.model.predict(X, verbose=0)
            all_predictions.append(pred)
        
        all_predictions = np.array(all_predictions)
        
        mean_pred = np.mean(all_predictions, axis=0)
        std_pred = np.std(all_predictions, axis=0)
        
        logger.info(f"蒙特卡洛预测完成")
        
        return mean_pred, std_pred, all_predictions
    
    def inverse_transform_predictions(self, predictions: np.ndarray, 
                                     n_features_original: int = 1) -> np.ndarray:
        """
        反向转换预测值
        
        Args:
            predictions: 归一化的预测值
            n_features_original: 原始特征数
            
        Returns:
            原始尺度的预测值
        """
        if self.scaler is None:
            logger.warning("没有提供缩放器，返回原始预测值")
            return predictions
        
        # 为反向转换创建完整的特征数组
        if predictions.ndim == 1:
            predictions = predictions.reshape(-1, 1)
        
        if predictions.shape[1] == 1 and n_features_original > 1:
            # 只有一个特征，需要填充其他特征
            dummy_features = np.zeros((predictions.shape[0], n_features_original))
            dummy_features[:, 0] = predictions[:, 0]
            predictions = dummy_features
        
        inverse_pred = self.scaler.inverse_transform(predictions)
        
        # 返回第一个特征
        return inverse_pred[:, 0]
    
    def get_prediction_interval(self, predictions: np.ndarray, 
                               confidence: float = 0.95) -> Tuple[np.ndarray, np.ndarray]:
        """
        计算预测区间
        
        Args:
            predictions: 预测值
            confidence: 置信度
            
        Returns:
            (lower_bound, upper_bound)
        """
        from scipy import stats
        
        z_score = stats.norm.ppf((1 + confidence) / 2)
        
        # 假设1%的误差范围（可根据实际情况调整）
        margin = z_score * np.abs(predictions) * 0.01
        
        lower_bound = predictions - margin
        upper_bound = predictions + margin
        
        return lower_bound, upper_bound
    
    def batch_predict(self, X_batches: list, return_original_scale: bool = False) -> list:
        """
        批量预测
        
        Args:
            X_batches: 输入序列列表
            return_original_scale: 是否返回原始尺度
            
        Returns:
            预测结果列表
        """
        predictions = []
        
        for X in X_batches:
            pred = self.model.predict(X, verbose=0)
            
            if return_original_scale:
                pred = self.inverse_transform_predictions(pred)
            
            predictions.append(pred)
        
        return predictions
