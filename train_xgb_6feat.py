import json
import numpy as np
import pandas as pd
import xgboost as xgb
import joblib
from pathlib import Path
from config import *
from config_model import XGB_CONFIG, FEATURE_GROUPS
from feature_engineering.vmd_process import sliding_window_vmd
from data_pipeline.data_processor import load_and_process_data, scale_train_test
from train_eval.eval_metrics import calc_metrics


def save_model_and_scalers(model, x_scaler, y_scaler, model_name, save_dir):
    """保存模型和标准化器"""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # 保存模型
    model_path = save_dir / f"{model_name}_model.json"
    model.save_model(str(model_path))
    print(f"✅ 模型已保存: {model_path}")

    # 保存标准化器
    if x_scaler is not None:
        x_scaler_path = save_dir / f"{model_name}_feature_scaler.pkl"
        joblib.dump(x_scaler, x_scaler_path)
        print(f"✅ 特征标准化器已保存: {x_scaler_path}")

    if y_scaler is not None:
        y_scaler_path = save_dir / f"{model_name}_target_scaler.pkl"
        joblib.dump(y_scaler, y_scaler_path)
        print(f"✅ 目标标准化器已保存: {y_scaler_path}")


def train_xgb(X_train, y_train, X_val, y_val, params):
    X_train_flat = X_train.reshape(X_train.shape[0], -1)
    X_val_flat = X_val.reshape(X_val.shape[0], -1)
    y_train_flat = y_train.reshape(-1)
    y_val_flat = y_val.reshape(-1)

    model = xgb.XGBRegressor(**params, random_state=42, n_jobs=-1, early_stopping_rounds=PATIENCE)
    model.fit(X_train_flat, y_train_flat,
              eval_set=[(X_train_flat, y_train_flat), (X_val_flat, y_val_flat)],
              verbose=False)
    y_pred = model.predict(X_val_flat)
    return y_pred.reshape(y_val.shape), model


def main():
    print(f"🚀 XGBoost + VMD")
    print(f"参数: {XGB_CONFIG}")
    print(f"特征组合: {XGB_CONFIG['features']}")
    print(f"K={XGB_CONFIG['K']}")

    df = load_and_process_data()
    X_power, y_power = sliding_window_vmd(df["实际功率(MW)"].values, K=XGB_CONFIG['K'])
    start = SEQ_LENGTH + PRED_LENGTH - 1

    # 提取XGBoost参数（去掉 features 和 K）
    xgb_params = {k: v for k, v in XGB_CONFIG.items() if k not in ['features', 'K']}

    results = {}

    # 用于保存最佳模型
    best_rmse = float('inf')
    best_model = None
    best_x_scaler = None
    best_y_scaler = None
    best_name = None
    best_features = None

    for name in XGB_CONFIG['features']:
        feats = FEATURE_GROUPS[name]
        print(f"\n===== {name} =====")

        other = [f for f in feats if f != "实际功率(MW)"]
        X = X_power
        if other:
            other_data = np.tile(df[other].values[start:start + len(X_power)][:, np.newaxis, :], (1, SEQ_LENGTH, 1))
            X = np.concatenate([X_power, other_data], axis=2)

        N = len(X)
        split = int(N * 0.8)

        # 需要标准化？XGBoost 不需要，但为了保存 scaler 给前端，这里创建 dummy
        from sklearn.preprocessing import MinMaxScaler
        dummy_scaler = MinMaxScaler()
        dummy_scaler.fit(X.reshape(-1, X.shape[2]))

        y_pred, model = train_xgb(X[:split], y_power[:split], X[split:], y_power[split:], xgb_params)
        y_true = y_power[split:].reshape(-1)
        y_pred = y_pred.reshape(-1)

        m = calc_metrics(y_true, y_pred)
        results[name] = m
        print(f"RMSE: {m['RMSE']:.3f} MW | MAE: {m['MAE']:.3f} MW | R²: {m['R2']:.3f}")

        with open(RESULT_DIR_XGB / f"{name}_vmd.json", "w") as f:
            json.dump({"K": XGB_CONFIG['K'], "params": xgb_params, "metrics": m}, f, indent=4)

        # 记录最佳模型
        if m['RMSE'] < best_rmse:
            best_rmse = m['RMSE']
            best_model = model
            best_name = name
            best_features = feats
            # XGBoost 不需要特征标准化，但为了前端统一，保存一个 dummy
            best_x_scaler = dummy_scaler
            # 目标标准化器需要创建
            y_scaler = MinMaxScaler()
            y_scaler.fit(y_true.reshape(-1, 1))
            best_y_scaler = y_scaler

    # 保存最佳模型
    if best_model is not None:
        save_model_and_scalers(best_model, best_x_scaler, best_y_scaler, "xgb", "models")
        print(f"\n✅ XGBoost 最佳模型已保存 (特征组合: {best_name}, RMSE: {best_rmse:.4f} MW)")

    print("\n" + "=" * 60)
    print("XGBoost + VMD 结果汇总")
    print("=" * 60)
    print(f"{'特征组合':<15} {'RMSE(MW)':<12} {'MAE(MW)':<12} {'R²':<10}")
    print("-" * 50)
    for name, m in results.items():
        print(f"{name:<15} {m['RMSE']:<12.3f} {m['MAE']:<12.3f} {m['R2']:<10.3f}")


if __name__ == "__main__":
    main()