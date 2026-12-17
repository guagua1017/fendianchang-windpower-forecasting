import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import joblib
from pathlib import Path
from config import *
from config_model import TCN_CONFIG, FEATURE_GROUPS
from feature_engineering.vmd_process import sliding_window_vmd
from data_pipeline.data_processor import load_and_process_data, create_seq_data, scale_train_test
from train_eval.base_trainer import train_and_predict
from train_eval.eval_metrics import calc_metrics
from models.tcn_model import TCNModel


def save_model_and_scalers(model, x_scaler, y_scaler, model_name, save_dir):
    """保存模型和标准化器"""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # 保存模型权重
    model_path = save_dir / f"{model_name}_model.pth"
    torch.save(model.state_dict(), model_path)
    print(f"✅ 模型已保存: {model_path}")

    # 保存标准化器（每个模型分开）
    x_scaler_path = save_dir / f"{model_name}_feature_scaler.pkl"
    y_scaler_path = save_dir / f"{model_name}_target_scaler.pkl"
    joblib.dump(x_scaler, x_scaler_path)
    joblib.dump(y_scaler, y_scaler_path)
    print(f"✅ 标准化器已保存: {x_scaler_path}, {y_scaler_path}")


def main():
    print(f"💻 运行设备: {DEVICE}")
    print(f"🚀 训练 TCN 模型")
    print(f"参数: lr={TCN_CONFIG['learning_rate']}, "
          f"kernel_size={TCN_CONFIG['kernel_size']}, num_channels={TCN_CONFIG['num_channels']}, "
          f"dropout={TCN_CONFIG['dropout']}, K={TCN_CONFIG['K']}")
    print(f"特征组合: {TCN_CONFIG['features']}")

    df = load_and_process_data()

    X_power, y_power = sliding_window_vmd(df["实际功率(MW)"].values, K=TCN_CONFIG['K'])
    start = SEQ_LENGTH + PRED_LENGTH - 1

    results = {}

    # 用于保存最佳模型
    best_rmse = float('inf')
    best_model_state = None
    best_x_scaler = None
    best_y_scaler = None
    best_input_dim = None
    best_name = None
    best_X_train_s = None
    best_y_train_s = None
    best_X_val_s = None
    best_y_val_s = None

    for name in TCN_CONFIG['features']:
        feats = FEATURE_GROUPS[name]
        print(f"\n===== {name} =====")

        other = [f for f in feats if f != "实际功率(MW)"]
        if other:
            other_data = np.tile(df[other].values[start:start + len(X_power)][:, np.newaxis, :], (1, SEQ_LENGTH, 1))
            X = np.concatenate([X_power, other_data], axis=2)
        else:
            X = X_power

        N = len(X)
        split = int(N * 0.8)
        X_train, X_val = X[:split], X[split:]
        y_train, y_val = y_power[:split], y_power[split:]

        # 注意：现在返回 6 个值
        X_train_s, X_val_s, y_train_s, y_val_s, x_scaler, y_scaler = scale_train_test(X_train, X_val, y_train, y_val)

        y_pred_s = train_and_predict(
            TCNModel,
            X_train_s, y_train_s, X_val_s, y_val_s,
            input_dim=X.shape[2],
            learning_rate=TCN_CONFIG['learning_rate']
        )

        y_true = y_scaler.inverse_transform(y_val_s.reshape(-1, 1)).flatten()
        y_pred = y_scaler.inverse_transform(y_pred_s.reshape(-1, 1)).flatten()

        metrics = calc_metrics(y_true, y_pred)
        print(f"RMSE: {metrics['RMSE']:.4f} MW | MAE: {metrics['MAE']:.4f} MW | R²: {metrics['R2']:.4f}")

        results[name] = metrics

        with open(RESULT_DIR_TCN / f"{name}.json", "w") as f:
            json.dump({"params": TCN_CONFIG, "metrics": metrics}, f, indent=4)

        # 记录最佳模型
        if metrics['RMSE'] < best_rmse:
            best_rmse = metrics['RMSE']
            best_input_dim = X.shape[2]
            best_name = name
            best_x_scaler = x_scaler
            best_y_scaler = y_scaler
            best_X_train_s = X_train_s
            best_y_train_s = y_train_s
            best_X_val_s = X_val_s
            best_y_val_s = y_val_s

    # 训练并保存最佳模型
    if best_x_scaler is not None:
        print(f"\n🏆 最佳特征组合: {best_name} (RMSE: {best_rmse:.4f} MW)")
        print(f"   正在重新训练最佳模型...")

        from train_eval.base_trainer import ModelTrainer
        from torch.utils.data import DataLoader
        from train_eval.base_trainer import WindDataset

        train_loader = DataLoader(WindDataset(best_X_train_s, best_y_train_s), batch_size=BATCH_SIZE, shuffle=True)
        val_loader = DataLoader(WindDataset(best_X_val_s, best_y_val_s), batch_size=BATCH_SIZE, shuffle=False)

        best_model = TCNModel(
            input_dim=best_input_dim,
            num_channels=TCN_CONFIG['num_channels'],
            kernel_size=TCN_CONFIG['kernel_size'],
            dropout=TCN_CONFIG['dropout']
        ).to(DEVICE)

        trainer = ModelTrainer(best_model, learning_rate=TCN_CONFIG['learning_rate'])
        trainer.train(train_loader, val_loader, verbose=True)

        if trainer.best_model is not None:
            best_model.load_state_dict(trainer.best_model)
            save_model_and_scalers(best_model, best_x_scaler, best_y_scaler, "tcn", "models")
            print(f"\n✅ TCN 最佳模型已保存 (特征组合: {best_name})")

    print("\n" + "=" * 60)
    print("TCN 结果汇总")
    print("=" * 60)
    for name, m in results.items():
        print(f"{name:<20} RMSE={m['RMSE']:.4f}MW MAE={m['MAE']:.4f}MW R²={m['R2']:.4f}")


if __name__ == "__main__":
    main()