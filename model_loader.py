import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import torch
import numpy as np
import pandas as pd
import joblib
from config_model import TCN_CONFIG, GRU_CONFIG, INFORMER_CONFIG
from models.tcn_model import TCNModel
from models.gru_model import GRUModel
from models.informer_model import InformerModel

BASE_DIR = Path(__file__).parent
MODEL_DIR = BASE_DIR / "models"
SCALER_DIR = BASE_DIR / "scalers"

# ==================== 特征组合 ====================
# TCN: 8D_FULL_WS2 (8个) + IMF (6个) = 14个特征
TCN_BASE_FEATURES = ['风速(m/s)', '风向(°)', '空气密度(kg/m³)', '实际功率(MW)',
                     '温度(℃)', '湿度(RH)', '气压(KPa)', '风速平方(m²/s²)']
TCN_IMF_FEATURES = ['imf1', 'imf2', 'imf3', 'imf4', 'imf5', 'imf6']
TCN_FEATURES = TCN_BASE_FEATURES + TCN_IMF_FEATURES  # 8 + 6 = 14

# GRU: 4D_CORE (4个) + IMF (3个) = 7个特征

GRU_BASE_FEATURES = ['风速(m/s)', '风向(°)', '空气密度(kg/m³)', '实际功率(MW)',
                     ]
GRU_IMF_FEATURES = ['imf1', 'imf2', 'imf3']
GRU_FEATURES = GRU_BASE_FEATURES + GRU_IMF_FEATURES  # 7 + 3 = 10

# Informer: 8D_FULL_WS2 (8个) + IMF (3个) = 11个特征
INFORMER_BASE_FEATURES = ['风速(m/s)', '风向(°)', '空气密度(kg/m³)', '实际功率(MW)',
                     '温度(℃)', '湿度(RH)', '气压(KPa)', '风速平方(m²/s²)']
INFORMER_IMF_FEATURES = ['imf1', 'imf2', 'imf3']
INFORMER_FEATURES = INFORMER_BASE_FEATURES + INFORMER_IMF_FEATURES  # 4 + 3 = 7

def get_features(model_name):
    if model_name == "TCN":
        return TCN_FEATURES
    elif model_name == "GRU":
        return GRU_FEATURES
    elif model_name == "Informer":
        return INFORMER_FEATURES
    else:
        raise ValueError(f"未知模型: {model_name}")


def vmd_decompose(signal, K=4, alpha=2000):
    from vmdpy import VMD
    tau, DC, init, tol = 0, 0, 1, 1e-7
    u, _, _ = VMD(signal, alpha, tau, K, DC, init, tol)
    return u.T


def sliding_window_vmd_predict(data, seq_len=96, K=4):
    """预测时：对最后一个窗口做VMD分解，只返回IMF分量"""
    n = len(data)
    if n < seq_len:
        raise ValueError(f"数据不足 {seq_len} 行，当前 {n} 行")

    window = data[-seq_len:]

    try:
        imfs = vmd_decompose(window, K=K)
    except:
        imfs = np.zeros((seq_len, K))

    # 只返回IMF分量，不包含原始功率（避免与 BASE_FEATURES 中的实际功率重复）
    feat = np.column_stack([imfs[:, k] for k in range(K)])

    return feat.reshape(1, seq_len, -1)


def load_model(model_name):
    if model_name == "TCN":
        model_path = MODEL_DIR / "tcn_model.pth"
        if not model_path.exists():
            return None
        model = TCNModel(
            input_dim=len(TCN_FEATURES),
            num_channels=TCN_CONFIG['num_channels'],
            kernel_size=TCN_CONFIG['kernel_size'],
            dropout=TCN_CONFIG['dropout']
        )
        model.load_state_dict(torch.load(model_path, map_location='cpu'))
        model.eval()
        return model

    elif model_name == "GRU":
        model_path = MODEL_DIR / "gru_model.pth"
        if not model_path.exists():
            return None
        model = GRUModel(
            input_dim=len(GRU_FEATURES),
            hidden_dim=GRU_CONFIG['hidden_dim'],
            num_layers=GRU_CONFIG['num_layers']
        )
        model.load_state_dict(torch.load(model_path, map_location='cpu'))
        model.eval()
        return model

    elif model_name == "Informer":
        model_path = MODEL_DIR / "informer_model.pth"
        if not model_path.exists():
            return None
        model = InformerModel(
            input_dim=len(INFORMER_FEATURES),
            d_model=INFORMER_CONFIG['d_model'],
            n_heads=INFORMER_CONFIG['n_heads'],
            num_layers=INFORMER_CONFIG['num_layers'],
            dropout=INFORMER_CONFIG['dropout']
        )
        model.load_state_dict(torch.load(model_path, map_location='cpu'))
        model.eval()
        return model

    else:
        return None


def load_scalers(model_name):
    name_lower = model_name.lower()
    x_scaler = joblib.load(SCALER_DIR / f"{name_lower}_feature_scaler.pkl")
    y_scaler = joblib.load(SCALER_DIR / f"{name_lower}_target_scaler.pkl")
    return x_scaler, y_scaler


def preprocess_data(df, model_name, seq_len=96):
    import numpy as np

    features = get_features(model_name)

    # 自动计算风速平方
    if '风速平方(m²/s²)' in features and '风速平方(m²/s²)' not in df.columns:
        if '风速(m/s)' in df.columns:
            df['风速平方(m²/s²)'] = df['风速(m/s)'] ** 2

    # 检查必需特征（排除IMF）
    required = [f for f in features if not f.startswith('imf')]
    missing = [f for f in required if f not in df.columns]
    if missing:
        raise ValueError(f"缺少特征: {missing}")

    # 获取K值
    if model_name == "TCN":
        K = TCN_CONFIG['K']
    elif model_name == "GRU":
        K = GRU_CONFIG['K']
    else:
        K = INFORMER_CONFIG['K']

    # VMD分解，得到IMF特征
    power_series = df['实际功率(MW)'].values
    X_imf = sliding_window_vmd_predict(power_series, seq_len=seq_len, K=K)

    # 获取其他特征（不包括功率，因为功率已在 BASE_FEATURES 中）
    other_features = [f for f in features if not f.startswith('imf')]

    if other_features:
        other_data = df[other_features].iloc[-1:].values
        other_data = np.tile(other_data[:, np.newaxis, :], (1, seq_len, 1))
        X = np.concatenate([X_imf, other_data], axis=2)
    else:
        X = X_imf

    # 标准化
    x_scaler, _ = load_scalers(model_name)
    N, T, F = X.shape
    X_scaled = x_scaler.transform(X.reshape(-1, F)).reshape(N, T, F)

    return torch.tensor(X_scaled, dtype=torch.float32)


def predict_real(model, X, model_name):
    with torch.no_grad():
        pred_scaled = model(X).numpy()

    _, y_scaler = load_scalers(model_name)
    pred = y_scaler.inverse_transform(pred_scaled)
    pred = np.maximum(pred, 0)

    return pred[0]