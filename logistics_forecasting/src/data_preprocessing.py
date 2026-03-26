"""
数据预处理模块：用于物流时间序列数据的清洗、归一化和序列化处理
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.model_selection import train_test_split
from typing import Tuple, List, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class LogisticsDataPreprocessor:
    """物流数据预处理器"""
    
    def __init__(self, scaler_type: str = 'minmax'):
        """
        初始化预处理器
        
        Args:
            scaler_type: 缩放器类型 ('minmax' or 'standard')
        """
        if scaler_type == 'minmax':
            self.scaler = MinMaxScaler()
        elif scaler_type == 'standard':
            self.scaler = StandardScaler()
        else:
            raise ValueError(f"Unknown scaler type: {scaler_type}")
        
        self.feature_columns = None
        self.scaler_params = {}
    
    def load_data(self, filepath: str) -> pd.DataFrame:
        """
        加载CSV数据
        
        Args:
            filepath: 数据文件路径
            
        Returns:
            DataFrame对象
        """
        try:
            data = pd.read_csv(filepath)
            logger.info(f"成功加载数据，形状: {data.shape}")
            return data
        except Exception as e:
            logger.error(f"加载数据失败: {e}")
            raise
    
    def handle_missing_values(self, data: pd.DataFrame, method: str = 'interpolate') -> pd.DataFrame:
        """
        处理缺失值
        
        Args:
            data: 输入数据
            method: 处理方法 ('interpolate', 'forward_fill', 'drop')
            
        Returns:
            处理后的数据
        """
        initial_missing = data.isnull().sum().sum()
        
        if method == 'interpolate':
            data = data.interpolate(method='linear')
        elif method == 'forward_fill':
            data = data.fillna(method='ffill').fillna(method='bfill')
        elif method == 'drop':
            data = data.dropna()
        
        final_missing = data.isnull().sum().sum()
        logger.info(f"缺失值处理: 初始{initial_missing} -> 最终{final_missing}")
        
        return data
    
    def handle_outliers(self, data: pd.DataFrame, method: str = 'iqr', 
                       threshold: float = 3.0) -> pd.DataFrame:
        """
        处理异常值
        
        Args:
            data: 输入数据
            method: 处理方法 ('iqr', 'zscore')
            threshold: IQR倍数或z-score阈值
            
        Returns:
            处理后的数据
        """
        numeric_cols = data.select_dtypes(include=[np.number]).columns
        
        if method == 'iqr':
            Q1 = data[numeric_cols].quantile(0.25)
            Q3 = data[numeric_cols].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - threshold * IQR
            upper_bound = Q3 + threshold * IQR
            
            for col in numeric_cols:
                data[col] = data[col].clip(lower_bound[col], upper_bound[col])
        
        elif method == 'zscore':
            from scipy import stats
            for col in numeric_cols:
                z_scores = np.abs(stats.zscore(data[col]))
                data[col] = data[col].mask(z_scores > threshold, data[col].mean())
        
        logger.info(f"异常值处理完成")
        return data
    
    def normalize_data(self, data: pd.DataFrame, feature_columns: Optional[List[str]] = None) -> np.ndarray:
        """
        数据归一化
        
        Args:
            data: 输入数据
            feature_columns: 要归一化的特征列
            
        Returns:
            归一化后的数据数组
        """
        if feature_columns is None:
            feature_columns = data.select_dtypes(include=[np.number]).columns.tolist()
        
        self.feature_columns = feature_columns
        normalized_data = self.scaler.fit_transform(data[feature_columns])
        
        logger.info(f"数据归一化完成，特征数: {len(feature_columns)}")
        return normalized_data
    
    def create_sequences(self, data: np.ndarray, seq_length: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        创建时间序列序列
        
        Args:
            data: 归一化后的数据，形状 (n_samples, n_features)
            seq_length: 序列长度
            
        Returns:
            (X, y) - 输入序列和目标值
        """
        X, y = [], []
        for i in range(len(data) - seq_length):
            X.append(data[i:i + seq_length])
            y.append(data[i + seq_length, 0])  # 预测第一个特征
        
        X = np.array(X)
        y = np.array(y)
        
        logger.info(f"序列创建完成，X形状: {X.shape}, y形状: {y.shape}")
        return X, y
    
    def split_data(self, X: np.ndarray, y: np.ndarray, 
                  train_ratio: float = 0.7, val_ratio: float = 0.15) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        分割数据为训练集、验证集和测试集
        
        Args:
            X: 输入特征
            y: 目标值
            train_ratio: 训练集比例
            val_ratio: 验证集比例
            
        Returns:
            (X_train, X_val, X_test, y_train, y_val, y_test)
        """
        test_ratio = 1 - train_ratio - val_ratio
        
        # 首先分离测试集
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=test_ratio, shuffle=False
        )
        
        # 然后从剩余数据中分离验证集
        val_size = val_ratio / (train_ratio + val_ratio)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_size, shuffle=False
        )
        
        logger.info(f"数据分割完成 - 训练: {X_train.shape[0]}, 验证: {X_val.shape[0]}, 测试: {X_test.shape[0]}")
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def inverse_transform(self, normalized_data: np.ndarray) -> np.ndarray:
        """
        反向归一化
        
        Args:
            normalized_data: 已归一化的数据
            
        Returns:
            原始尺度的数据
        """
        return self.scaler.inverse_transform(normalized_data)
    
    def process_pipeline(self, filepath: str, seq_length: int = 24, 
                        train_ratio: float = 0.7) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        完整的数据处理流程
        
        Args:
            filepath: 数据文件路径
            seq_length: 时间序列长度
            train_ratio: 训练集比例
            
        Returns:
            处理后的数据集
        """
        # 加载数据
        data = self.load_data(filepath)
        
        # 处理缺失值
        data = self.handle_missing_values(data)
        
        # 处理异常值
        data = self.handle_outliers(data)
        
        # 归一化
        normalized = self.normalize_data(data)
        
        # 创建序列
        X, y = self.create_sequences(normalized, seq_length)
        
        # 分割数据
        X_train, X_val, X_test, y_train, y_val, y_test = self.split_data(X, y, train_ratio)
        
        logger.info("数据处理流程完成")
        
        return X_train, X_val, X_test, y_train, y_val, y_test
