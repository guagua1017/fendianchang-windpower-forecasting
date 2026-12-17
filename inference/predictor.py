import torch
import numpy as np
from config import DEVICE

class Predictor:
    def __init__(self, model, scaler_x, scaler_y):
        self.model = model.to(DEVICE)
        self.scaler_x = scaler_x
        self.scaler_y = scaler_y
        self.model.eval()

    def predict(self, X):
        X = torch.tensor(X, dtype=torch.float32).to(DEVICE)
        with torch.no_grad():
            pred_scaled = self.model(X).cpu().numpy()
        pred_real = self.scaler_y.inverse_transform(pred_scaled.reshape(-1, 1)).flatten()
        return pred_real