"""
生成模拟物流数据
"""
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path


def generate_logistics_data(n_days: int = 90, 
                           n_samples_per_day: int = 24,
                           noise_level: float = 0.1,
                           save_path: str = None) -> pd.DataFrame:
    """
    生成模拟物流数据
    
    Args:
        n_days: 生成天数
        n_samples_per_day: 每天样本数（小时数）
        noise_level: 噪声等级
        save_path: 保存路径
        
    Returns:
        数据框
    """
    
    n_samples = n_days * n_samples_per_day
    
    # 时间戳
    start_date = datetime(2024, 1, 1)
    timestamps = [start_date + timedelta(hours=i) for i in range(n_samples)]
    
    # 生成产生基础模式：
    # 1. 趋势：线性增长
    trend = np.linspace(100, 150, n_samples)
    
    # 2. 每日周期性（白天配送量多，夜间少）
    daily_pattern = 50 * np.sin(2 * np.pi * np.arange(n_samples) / n_samples_per_day)
    
    # 3. 每周周期性（周末配送量偏低）
    weekly_pattern = 30 * np.sin(2 * np.pi * np.arange(n_samples) / (7 * n_samples_per_day))
    
    # 4. 随机噪声
    noise = np.random.normal(0, noise_level * 50, n_samples)
    
    # 5. 偶发异常值（表示特殊事件或流量激增）
    anomalies = np.zeros(n_samples)
    anomaly_indices = np.random.choice(n_samples, size=int(n_samples * 0.05), replace=False)
    anomalies[anomaly_indices] = np.random.normal(0, 30, len(anomaly_indices))
    
    # 综合生成最终数据
    delivery_volume = trend + daily_pattern + weekly_pattern + noise + anomalies
    
    # 确保非负
    delivery_volume = np.maximum(delivery_volume, 0)
    
    # 创建数据框
    data = pd.DataFrame({
        'timestamp': timestamps,
        'delivery_volume': delivery_volume,
        'hour': [t.hour for t in timestamps],
        'day_of_week': [t.weekday() for t in timestamps],
        'day_of_month': [t.day for t in timestamps],
        'month': [t.month for t in timestamps]
    })
    
    # 添加移动平均特征
    data['sma_24'] = data['delivery_volume'].rolling(window=24).mean()
    data['sma_7'] = data['delivery_volume'].rolling(window=7).mean()
    
    # 处理NaN值
    data = data.fillna(method='bfill').fillna(method='ffill')
    
    # 保存数据
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        data.to_csv(save_path, index=False)
        print(f"数据已保存到: {save_path}")
    
    print(f"\n生成的物流数据统计:")
    print(f"  样本数: {len(data)}")
    print(f"  时间跨度: {data['timestamp'].min()} 到 {data['timestamp'].max()}")
    print(f"  配送量 - 均值: {data['delivery_volume'].mean():.2f}, "
          f"标准差: {data['delivery_volume'].std():.2f}")
    print(f"  配送量范围: [{data['delivery_volume'].min():.2f}, {data['delivery_volume'].max():.2f}]")
    
    return data


if __name__ == '__main__':
    # 生成数据
    data = generate_logistics_data(
        n_days=90,
        n_samples_per_day=24,
        noise_level=0.15,
        save_path='./logistics_forecasting/data/logistics_data.csv'
    )
    
    print("\n数据样本:")
    print(data.head(10))
