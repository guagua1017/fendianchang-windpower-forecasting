import torch
import torch.nn as nn
from config_model import TCN_CONFIG


class Chomp1d(nn.Module):
    """移除多余填充"""

    def __init__(self, chomp_size):
        super(Chomp1d, self).__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        return x[:, :, :-self.chomp_size].contiguous()


class TemporalBlock(nn.Module):
    def __init__(self, n_inputs, n_outputs, kernel_size, stride, dilation, padding, dropout=0.1):
        super(TemporalBlock, self).__init__()
        self.conv1 = nn.Conv1d(n_inputs, n_outputs, kernel_size,
                               stride=stride, padding=padding, dilation=dilation)
        self.chomp1 = Chomp1d(padding)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)

        self.conv2 = nn.Conv1d(n_outputs, n_outputs, kernel_size,
                               stride=stride, padding=padding, dilation=dilation)
        self.chomp2 = Chomp1d(padding)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)

        self.net = nn.Sequential(
            self.conv1, self.chomp1, self.relu1, self.dropout1,
            self.conv2, self.chomp2, self.relu2, self.dropout2
        )
        self.downsample = nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None
        self.relu = nn.ReLU()
        self.init_weights()

    def init_weights(self):
        self.conv1.weight.data.normal_(0, 0.01)
        self.conv2.weight.data.normal_(0, 0.01)
        if self.downsample is not None:
            self.downsample.weight.data.normal_(0, 0.01)

    def forward(self, x):
        out = self.net(x)
        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)


class TCNModel(nn.Module):
    def __init__(self, input_dim,
                 num_channels=None,
                 kernel_size=None,
                 dropout=None,
                 pred_len=4):
        super(TCNModel, self).__init__()

        # 从 config_model 获取参数，如果传入则用传入值
        self.num_channels = num_channels if num_channels is not None else TCN_CONFIG.get('num_channels', [32, 32, 64])
        self.kernel_size = kernel_size if kernel_size is not None else TCN_CONFIG.get('kernel_size', 3)
        self.dropout = dropout if dropout is not None else TCN_CONFIG.get('dropout', 0.1)

        layers = []
        num_levels = len(self.num_channels)

        for i in range(num_levels):
            dilation_size = 2 ** i
            in_channels = input_dim if i == 0 else self.num_channels[i - 1]
            out_channels = self.num_channels[i]
            layers += [TemporalBlock(in_channels, out_channels, self.kernel_size, stride=1,
                                     dilation=dilation_size, padding=(self.kernel_size - 1) * dilation_size,
                                     dropout=self.dropout)]

        self.network = nn.Sequential(*layers)
        self.fc = nn.Linear(self.num_channels[-1], pred_len)

    def forward(self, x):
        # x: (batch, seq_len, input_dim) -> 转置为 (batch, input_dim, seq_len)
        x = x.permute(0, 2, 1)
        x = self.network(x)
        # 取最后一个时间步
        x = x[:, :, -1]
        x = self.fc(x)
        return x