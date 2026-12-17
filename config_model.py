# config_model.py
"""模型超参数配置（贝叶斯优化结果）"""

# ==================== 所有特征组合 ====================
FEATURE_GROUPS = {
    "7D_FULL": ['风速(m/s)', '风向(°)', '空气密度(kg/m³)', '实际功率(MW)', '温度(℃)', '湿度(RH)', '气压(KPa)'],
    "8D_FULL_WS2": ['风速(m/s)', '风向(°)', '空气密度(kg/m³)', '实际功率(MW)', '温度(℃)', '湿度(RH)', '气压(KPa)', '风速平方(m²/s²)'],
    "4D_CORE": ['风速(m/s)', '风向(°)', '空气密度(kg/m³)', '实际功率(MW)'],
    "ONLY_POWER": ['实际功率(MW)'],
}

# ==================== GRU 配置 ====================
GRU_CONFIG = {
    'learning_rate': 0.0009,
    'hidden_dim': 35,
    'num_layers': 1,
    'dropout': 0.5,
    'K': 3,
    'features': ['7D_FULL', '8D_FULL_WS2', '4D_CORE']  # GRU 只用这个特征组合
}

# ==================== LSTM 配置 ====================
LSTM_CONFIG = {
    'learning_rate': 0.0073,
    'hidden_dim': 93,
    'num_layers': 1,
    'dropout': 0.1,
    'K': 3,
    'features': ['7D_FULL', '8D_FULL_WS2', '4D_CORE']  # LSTM 用这些
}

# ==================== TCN 配置 ====================
TCN_CONFIG = {
    'learning_rate': 0.0005,
    'num_channels': [63, 126, 126],
    'kernel_size': 2,
    'dropout': 0.19,
    'K': 6,
    'features': ['7D_FULL', '8D_FULL_WS2', '4D_CORE']
}

# ==================== Informer 配置 ====================
INFORMER_CONFIG = {
    'learning_rate': 0.0017,
    'd_model': 46,
    'n_heads': 1,
    'num_layers': 1,
    'dropout': 0.31,
    'K': 3,
    'features': ['7D_FULL', '8D_FULL_WS2', '4D_CORE']
}

# ==================== XGBoost 配置 ====================
XGB_CONFIG = {
    'max_depth': 3,
    'learning_rate': 0.25,
    'subsample': 1.0,
    'colsample_bytree': 1.0,
    'n_estimators': 200,
    'K': 3,
    'features': ['7D_FULL', '8D_FULL_WS2', '4D_CORE', 'ONLY_POWER']
}