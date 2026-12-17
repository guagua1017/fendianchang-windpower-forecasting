import torch
import torch.nn as nn
import torch.optim as optim
import copy
import numpy as np
from torch.utils.data import DataLoader, Dataset
from config import DEVICE, EPOCHS, PATIENCE, MIN_DELTA, PRED_LENGTH


class WeightedMSELoss(nn.Module):
    """加权 MSE 损失 - 关注高功率区"""

    def __init__(self, low_threshold=5, high_threshold=30, low_weight=0.3, high_weight=1.5):
        super().__init__()
        self.low_threshold = low_threshold
        self.high_threshold = high_threshold
        self.low_weight = low_weight
        self.high_weight = high_weight

    def forward(self, y_pred, y_true):
        weight = torch.ones_like(y_true)
        weight[y_true < self.low_threshold] = self.low_weight
        weight[y_true > self.high_threshold] = self.high_weight
        return torch.mean(weight * (y_pred - y_true) ** 2)


class WindDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class ModelTrainer:
    def __init__(self, model, learning_rate, weight_decay=1e-4):
        self.model = model.to(DEVICE)
        self.criterion = WeightedMSELoss(low_threshold=5, high_threshold=30,
                                         low_weight=0.3, high_weight=1.5)
        self.optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=EPOCHS)
        self.best_val_loss = float('inf')
        self.best_model = None
        self.counter = 0

    def train_epoch(self, loader):
        self.model.train()
        total_loss = 0.0
        for X_batch, y_batch in loader:
            X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)
            self.optimizer.zero_grad()
            y_pred = self.model(X_batch)
            loss = self.criterion(y_pred, y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            total_loss += loss.item() * X_batch.size(0)
        return total_loss / len(loader.dataset)

    def validate_epoch(self, loader):
        self.model.eval()
        total_loss = 0.0
        with torch.no_grad():
            for X_batch, y_batch in loader:
                X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)
                y_pred = self.model(X_batch)
                loss = self.criterion(y_pred, y_batch)
                total_loss += loss.item() * X_batch.size(0)
        avg_loss = total_loss / len(loader.dataset)

        if avg_loss < self.best_val_loss - MIN_DELTA:
            self.best_val_loss = avg_loss
            self.best_model = copy.deepcopy(self.model.state_dict())
            self.counter = 0
        else:
            self.counter += 1
        return avg_loss

    def train(self, train_loader, val_loader, verbose=True):
        for epoch in range(EPOCHS):
            train_loss = self.train_epoch(train_loader)
            val_loss = self.validate_epoch(val_loader)
            self.scheduler.step()

            if verbose and (epoch + 1) % 5 == 0:
                print(f"Epoch {epoch + 1}/{EPOCHS} | 训练损失: {train_loss:.6f} | 验证损失: {val_loss:.6f}")

            if self.counter >= PATIENCE:
                if verbose:
                    print(f"早停触发于第 {epoch + 1} 轮 | 最佳验证损失: {self.best_val_loss:.6f}")
                break
        return self.best_val_loss


def train_and_predict(model_class, X_train, y_train, X_val, y_val, input_dim,
                      learning_rate=0.001, batch_size=32, verbose=True):
    """
    通用训练函数
    模型参数由模型内部从 config_model 自动读取
    """
    train_loader = DataLoader(WindDataset(X_train, y_train), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(WindDataset(X_val, y_val), batch_size=batch_size, shuffle=False)

    model = model_class(input_dim=input_dim).to(DEVICE)
    trainer = ModelTrainer(model, learning_rate=learning_rate)
    trainer.train(train_loader, val_loader, verbose=verbose)

    if trainer.best_model is not None:
        model.load_state_dict(trainer.best_model)

    model.eval()
    preds = []
    with torch.no_grad():
        for x, _ in val_loader:
            x = x.to(DEVICE)
            preds.append(model(x).cpu().numpy())

    return np.concatenate(preds, axis=0)