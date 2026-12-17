import numpy as np
from vmdpy import VMD


def vmd_decompose(signal, K=4, alpha=2000):
    """
    VMD分解单个信号
    参数:
        signal: 一维信号 (seq_len,)
        K: 分解层数
    返回:
        imfs: (seq_len, K) 每个IMF分量
    """
    tau = 0
    DC = 0
    init = 1
    tol = 1e-7
    u, _, _ = VMD(signal, alpha, tau, K, DC, init, tol)
    # u 形状: (K, seq_len)，转置为 (seq_len, K)
    return u.T


def sliding_window_vmd(data, seq_len=96, pred_len=4, K=4):
    """
    滑动窗口VMD：每个窗口独立分解，无数据泄漏
    返回:
        X: (n_windows, seq_len, 1 + K)  特征矩阵（原始功率 + K个IMF）
        y: (n_windows, pred_len)        目标值
    """
    X, y = [], []
    n = len(data)

    print(f"  滑动窗口VMD处理中... (共 {n - seq_len - pred_len + 1} 个窗口)")

    for i in range(n - seq_len - pred_len + 1):
        # 取当前窗口的历史数据
        window = data[i:i + seq_len]

        # VMD分解当前窗口
        try:
            imfs = vmd_decompose(window, K=K)  # (seq_len, K)
        except:
            imfs = np.zeros((seq_len, K))

        # 特征：原始功率 + K个IMF分量
        feat = np.column_stack([window] + [imfs[:, k] for k in range(K)])
        X.append(feat)

        # 目标：窗口后的 pred_len 个点
        y.append(data[i + seq_len:i + seq_len + pred_len])

    X = np.array(X)
    y = np.array(y)

    # 确保 X 总是 3 维（当只有一个窗口时，X 是 2 维）
    if X.ndim == 2:
        X = X.reshape(1, X.shape[0], X.shape[1])

    return X, y