"""
主训练脚本：完整的训练流程
"""
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import numpy as np
import sys
from pathlib import Path

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent))

from logistics_forecasting.src.data_preprocessing import LogisticsDataPreprocessor
from logistics_forecasting.src.models import create_model
from logistics_forecasting.src.trainer import ModelTrainer
from logistics_forecasting.src.evaluator import ModelEvaluator
from logistics_forecasting.configs.config import (
    data_config, model_config, training_config
)
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def main():
    """主函数"""
    
    logger.info("="*50)
    logger.info("开始物流时间序列预测项目")
    logger.info("="*50)
    
    # 1. 数据预处理
    logger.info("\n【步骤1】数据预处理")
    logger.info("-"*50)
    
    preprocessor = LogisticsDataPreprocessor(scaler_type=data_config.SCALER_TYPE)
    
    X_train, X_val, X_test, y_train, y_val, y_test = preprocessor.process_pipeline(
        filepath=data_config.DATA_PATH,
        seq_length=data_config.SEQUENCE_LENGTH,
        train_ratio=data_config.TRAIN_RATIO
    )
    
    # 2. 创建模型
    logger.info("\n【步骤2】创建模型")
    logger.info("-"*50)
    
    model = create_model(
        model_type=model_config.MODEL_TYPE,
        sequence_length=data_config.SEQUENCE_LENGTH,
        n_features=model_config.N_FEATURES
    )
    
    logger.info(f"模型类型: {model_config.MODEL_TYPE}")
    logger.info(f"模型参数数量: {model.count_params():,}")
    
    # 3. 训练模型
    logger.info("\n【步骤3】训练模型")
    logger.info("-"*50)
    
    trainer = ModelTrainer(model, model_name=f'logistics_{model_config.MODEL_TYPE}')
    
    history = trainer.train(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        epochs=training_config.EPOCHS,
        batch_size=training_config.BATCH_SIZE,
        checkpoint_dir=data_config.CHECKPOINT_DIR
    )
    
    # 4. 模型评估
    logger.info("\n【步骤4】模型评估")
    logger.info("-"*50)
    
    # 在测试集上评估
    y_test_pred = trainer.predict(X_test)
    test_metrics = ModelEvaluator.get_all_metrics(y_test, y_test_pred)
    
    logger.info("\n测试集评估结果:")
    for metric_name, metric_value in test_metrics.items():
        logger.info(f"  {metric_name}: {metric_value:.6f}")
    
    # 5. 保存模型和结果
    logger.info("\n【步骤5】保存模型和结果")
    logger.info("-"*50)
    
    model_path = trainer.save_model(save_dir=data_config.MODEL_DIR, format_type='h5')
    history_path = trainer.save_training_history(save_dir=data_config.LOGS_DIR)
    
    # 6. 生成报告
    logger.info("\n【步骤6】生成报告")
    logger.info("-"*50)
    
    report = f"""
物流时间序列预测模型训练报告
==================================

项目配置:
---------
模型类型: {model_config.MODEL_TYPE}
序列长度: {data_config.SEQUENCE_LENGTH}小时
训练样本数: {len(X_train)}
验证样本数: {len(X_val)}
测试样本数: {len(X_test)}

训练配置:
---------
总轮数: {training_config.EPOCHS}
批大小: {training_config.BATCH_SIZE}
实际训练轮数: {len(history['loss'])}

测试集性能:
-----------
MSE: {test_metrics['MSE']:.6f}
MAE: {test_metrics['MAE']:.6f}
RMSE: {test_metrics['RMSE']:.6f}
MAPE: {test_metrics['MAPE']:.2f}%
R²: {test_metrics['R2']:.6f}

输出文件:
---------
模型: {model_path}
训练历史: {history_path}
"""
    
    logger.info(report)
    
    # 保存报告
    report_path = f"{data_config.LOGS_DIR}/training_report.txt"
    Path(report_path).parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report)
    
    logger.info(f"报告已保存到: {report_path}")
    
    logger.info("\n" + "="*50)
    logger.info("训练完成！")
    logger.info("="*50)
    
    return trainer, preprocessor, test_metrics


if __name__ == '__main__':
    trainer, preprocessor, metrics = main()
