import torch
import torch.nn as nn
import math
from config_model import INFORMER_CONFIG


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        d_model = d_model if d_model % 2 == 0 else d_model + 1
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)
        self.actual_d_model = d_model

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :self.actual_d_model]


class InformerModel(nn.Module):
    def __init__(self, input_dim, d_model=None, n_heads=None, num_layers=None, dropout=None, pred_len=4):
        super().__init__()

        # 从 config_model 读取
        self.d_model = d_model if d_model is not None else INFORMER_CONFIG.get('d_model', 32)
        self.n_heads = n_heads if n_heads is not None else INFORMER_CONFIG.get('n_heads', 2)
        self.num_layers = num_layers if num_layers is not None else INFORMER_CONFIG.get('num_layers', 1)
        self.dropout = dropout if dropout is not None else INFORMER_CONFIG.get('dropout', 0.1)

        # 确保 d_model 是偶数
        if self.d_model % 2 != 0:
            self.d_model += 1

        # 确保 d_model 能被 n_heads 整除
        while self.d_model % self.n_heads != 0:
            self.d_model += 1

        self.input_fc = nn.Linear(input_dim, self.d_model)
        self.pos_encoding = PositionalEncoding(self.d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=self.n_heads,
            dim_feedforward=self.d_model * 4,
            dropout=self.dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=self.num_layers)
        self.output_fc = nn.Linear(self.d_model, pred_len)

    def forward(self, x):
        x = self.input_fc(x)
        x = self.pos_encoding(x)
        x = self.transformer(x)
        x = x[:, -1, :]
        x = self.output_fc(x)
        return x