"""
模型评估模块：包含各种评估指标和可视化功能
"""
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelEvaluator:
    """模型评估器"""
    
    @staticmethod
    def calculate_mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        计算均方误差 (MSE)
        
        Args:
            y_true: 真实值
            y_pred: 预测值
            
        Returns:
            MSE值
        """
        return mean_squared_error(y_true, y_pred)
    
    @staticmethod
    def calculate_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        计算平均绝对误差 (MAE)
        
        Args:
            y_true: 真实值
            y_pred: 预测值
            
        Returns:
            MAE值
        """
        return mean_absolute_error(y_true, y_pred)
    
    @staticmethod
    def calculate_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        计算均方根误差 (RMSE)
        
        Args:
            y_true: 真实值
            y_pred: 预测值
            
        Returns:
            RMSE值
        """
        mse = mean_squared_error(y_true, y_pred)
        return np.sqrt(mse)
    
    @staticmethod
    def calculate_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        计算平均百分比误差 (MAPE)
        
        Args:
            y_true: 真实值
            y_pred: 预测值
            
        Returns:
            MAPE值（百分比）
        """
        # 避免除以零
        mask = y_true != 0
        y_true_masked = y_true[mask]
        y_pred_masked = y_pred[mask]
        
        if len(y_true_masked) == 0:
            return np.inf
        
        return np.mean(np.abs((y_true_masked - y_pred_masked) / y_true_masked)) * 100
    
    @staticmethod
    def calculate_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        计算R²分数
        
        Args:
            y_true: 真实值
            y_pred: 预测值
            
        Returns:
            R²分数
        """
        return r2_score(y_true, y_pred)
    
    @staticmethod
    def get_all_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
        """
        计算所有评估指标
        
        Args:
            y_true: 真实值
            y_pred: 预测值
            
        Returns:
            包含所有指标的字典
        """
        metrics = {
            'MSE': ModelEvaluator.calculate_mse(y_true, y_pred),
            'MAE': ModelEvaluator.calculate_mae(y_true, y_pred),
            'RMSE': ModelEvaluator.calculate_rmse(y_true, y_pred),
            'MAPE': ModelEvaluator.calculate_mape(y_true, y_pred),
            'R2': ModelEvaluator.calculate_r2(y_true, y_pred)
        }
        
        logger.info(f"评估指标 - MSE: {metrics['MSE']:.6f}, MAE: {metrics['MAE']:.6f}, "
                   f"RMSE: {metrics['RMSE']:.6f}, MAPE: {metrics['MAPE']:.2f}%, "
                   f"R2: {metrics['R2']:.6f}")
        
        return metrics
    
    @staticmethod
    def plot_predictions(y_true: np.ndarray, y_pred: np.ndarray, 
                        title: str = "Predictions vs Actual",
                        save_path: str = None):
        """
        绘制预测值vs真实值
        
        Args:
            y_true: 真实值
            y_pred: 预测值
            title: 图表标题
            save_path: 保存路径（可选）
        """
        plt.figure(figsize=(12, 6))
        
        plt.plot(y_true, label='Actual', linewidth=2, marker='o', markersize=4)
        plt.plot(y_pred, label='Predicted', linewidth=2, marker='s', markersize=4)
        
        plt.title(title, fontsize=14, fontweight='bold')
        plt.xlabel('Time Step', fontsize=12)
        plt.ylabel('Value', fontsize=12)
        plt.legend(fontsize=11)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=300)
            logger.info(f"图表已保存到: {save_path}")
        
        plt.show()
    
    @staticmethod
    def plot_residuals(y_true: np.ndarray, y_pred: np.ndarray,
                      title: str = "Prediction Residuals",
                      save_path: str = None):
        """
        绘制残差图
        
        Args:
            y_true: 真实值
            y_pred: 预测值
            title: 图表标题
            save_path: 保存路径（可选）
        """
        residuals = y_true - y_pred.flatten()
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # 残差时间序列
        axes[0].plot(residuals, linewidth=1.5, color='steelblue')
        axes[0].axhline(y=0, color='r', linestyle='--', linewidth=1)
        axes[0].set_title(f'{title} over Time', fontsize=12, fontweight='bold')
        axes[0].set_xlabel('Time Step', fontsize=11)
        axes[0].set_ylabel('Residual', fontsize=11)
        axes[0].grid(True, alpha=0.3)
        
        # 残差直方图
        axes[1].hist(residuals, bins=30, color='steelblue', edgecolor='black', alpha=0.7)
        axes[1].axvline(x=0, color='r', linestyle='--', linewidth=2)
        axes[1].set_title('Residual Distribution', fontsize=12, fontweight='bold')
        axes[1].set_xlabel('Residual', fontsize=11)
        axes[1].set_ylabel('Frequency', fontsize=11)
        axes[1].grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=300)
            logger.info(f"残差图已保存到: {save_path}")
        
        plt.show()
    
    @staticmethod
    def plot_error_distribution(y_true: np.ndarray, y_pred: np.ndarray,
                               title: str = "Error Distribution",
                               save_path: str = None):
        """
        绘制错误分布
        
        Args:
            y_true: 真实值
            y_pred: 预测值
            title: 图表标题
            save_path: 保存路径（可选）
        """
        absolute_errors = np.abs(y_true - y_pred.flatten())
        
        plt.figure(figsize=(10, 6))
        
        plt.hist(absolute_errors, bins=30, color='coral', edgecolor='black', alpha=0.7)
        plt.axvline(x=np.mean(absolute_errors), color='blue', linestyle='--', 
                   linewidth=2, label=f'Mean: {np.mean(absolute_errors):.4f}')
        plt.axvline(x=np.median(absolute_errors), color='green', linestyle='--', 
                   linewidth=2, label=f'Median: {np.median(absolute_errors):.4f}')
        
        plt.title(title, fontsize=14, fontweight='bold')
        plt.xlabel('Absolute Error', fontsize=12)
        plt.ylabel('Frequency', fontsize=12)
        plt.legend(fontsize=11)
        plt.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()
        
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=300)
            logger.info(f"错误分布图已保存到: {save_path}")
        
        plt.show()
    
    @staticmethod
    def plot_training_history(history: dict, save_path: str = None):
        """
        绘制训练历史
        
        Args:
            history: 训练历史字典
            save_path: 保存路径（可选）
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # 损失曲线
        axes[0].plot(history['loss'], label='Training Loss', linewidth=2)
        if 'val_loss' in history:
            axes[0].plot(history['val_loss'], label='Validation Loss', linewidth=2)
        axes[0].set_title('Model Loss', fontsize=12, fontweight='bold')
        axes[0].set_xlabel('Epoch', fontsize=11)
        axes[0].set_ylabel('Loss', fontsize=11)
        axes[0].legend(fontsize=10)
        axes[0].grid(True, alpha=0.3)
        
        # MAE曲线
        if 'mae' in history:
            axes[1].plot(history['mae'], label='Training MAE', linewidth=2)
            if 'val_mae' in history:
                axes[1].plot(history['val_mae'], label='Validation MAE', linewidth=2)
            axes[1].set_title('Model MAE', fontsize=12, fontweight='bold')
            axes[1].set_xlabel('Epoch', fontsize=11)
            axes[1].set_ylabel('MAE', fontsize=11)
            axes[1].legend(fontsize=10)
            axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=300)
            logger.info(f"训练历史图已保存到: {save_path}")
        
        plt.show()
