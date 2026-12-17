import torch
import torch.nn as nn
from config_model import LSTM_CONFIG


class LSTMModel(nn.Module):
    def __init__(self, input_dim, hidden_dim=None, num_layers=None, dropout=None, pred_len=4):
        super().__init__()
        self.hidden_dim = hidden_dim if hidden_dim is not None else LSTM_CONFIG.get('hidden_dim', 64)
        self.num_layers = num_layers if num_layers is not None else LSTM_CONFIG.get('num_layers', 2)
        self.dropout = dropout if dropout is not None else LSTM_CONFIG.get('dropout', 0.0)

        self.lstm = nn.LSTM(input_dim, self.hidden_dim, self.num_layers, batch_first=True, dropout=self.dropout)
        self.fc = nn.Linear(self.hidden_dim, pred_len)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out