import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from config import *


def load_and_process_data():
    """加载并预处理数据"""
    df_power = pd.read_excel(POWER_FILE)
    df_weather = pd.read_excel(WEATHER_FILE)

    # 合并日期和时间
    df_power['时间戳'] = pd.to_datetime(df_power['日期'].astype(str) + ' ' + df_power['时间'].astype(str))
    df_weather['时间戳'] = pd.to_datetime(df_weather['日期'].astype(str) + ' ' + df_weather['时间'].astype(str))

    df_power = df_power.drop(columns=['日期', '时间'])
    df_weather = df_weather.drop(columns=['日期', '时间'])

    # 去重并合并
    df_power = df_power.drop_duplicates(subset=['时间戳'])
    df_weather = df_weather.drop_duplicates(subset=['时间戳'])

    df = pd.merge(df_power, df_weather, on="时间戳", how="inner")
    df = df.set_index('时间戳').sort_index()

    # 删除无用列
    drop_cols = ['层高(m)', '风场编号', '集电线编号', '短期原始(MW)',
                 '短期预测功率(MW)', '短期人工修正功率(MW)', '短期上报功率(MW)']
    for col in drop_cols:
        if col in df.columns:
            df = df.drop(columns=[col])

    # 添加风速平方
    if '风速(m/s)' in df.columns:
        df['风速平方(m²/s²)'] = df['风速(m/s)'] ** 2

    # 删除功率缺失值
    df = df.dropna(subset=['实际功率(MW)'])

    # 其他列前向填充
    for col in df.columns:
        if col != '实际功率(MW)' and df[col].isnull().sum() > 0:
            df[col] = df[col].fillna(method='ffill').fillna(method='bfill')

    return df


def create_seq_data(data, target_col_idx, seq_len=SEQ_LENGTH, pred_len=PRED_LENGTH):
    """创建序列数据"""
    X, y = [], []
    for i in range(len(data) - seq_len - pred_len + 1):
        X.append(data[i:i + seq_len])
        y.append(data[i + seq_len:i + seq_len + pred_len, target_col_idx])
    return np.array(X), np.array(y)


def scale_train_test(X_train, X_val, y_train, y_val):
    """
    只在训练集上拟合，然后变换验证集
    返回: X_train_s, X_val_s, y_train_s, y_val_s, X_scaler, y_scaler
    """
    N_train, T, F = X_train.shape
    N_val, T, F = X_val.shape

    # 特征标准化器
    X_scaler = MinMaxScaler()
    X_train_scaled = X_scaler.fit_transform(X_train.reshape(-1, F)).reshape(N_train, T, F)
    X_val_scaled = X_scaler.transform(X_val.reshape(-1, F)).reshape(N_val, T, F)

    # 目标值标准化器
    y_scaler = MinMaxScaler()
    y_train_scaled = y_scaler.fit_transform(y_train.reshape(-1, 1)).reshape(N_train, -1)
    y_val_scaled = y_scaler.transform(y_val.reshape(-1, 1)).reshape(N_val, -1)

    return X_train_scaled, X_val_scaled, y_train_scaled, y_val_scaled, X_scaler, y_scaler