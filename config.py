import torch
from pathlib import Path
import warnings

warnings.filterwarnings('ignore')

# ==================== 基础配置 ====================
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
BASE_DIR = Path(r"D:\fendianchang")

# ==================== 数据路径 ====================
DATA_DIR = BASE_DIR / "raw_data"
POWER_FILE = DATA_DIR / "20190101-20190521-东电茂霖（经棚）碧柳河风电场-碧柳河集电线-功率报表.xls"
WEATHER_FILE = DATA_DIR / "20190101-20190522-东电茂霖（经棚）碧柳河风电场-碧柳河集电线-天气预报信息报表.xls"

# ==================== 时序参数 ====================
SEQ_LENGTH = 96
PRED_LENGTH = 4

# ==================== 训练参数 ====================
BATCH_SIZE = 32
EPOCHS = 100
WEIGHT_DECAY = 1e-4
PATIENCE = 10
MIN_DELTA = 1e-6
GRAD_CLIP_NORM = 1.0

# ==================== 结果保存路径 ====================
RESULT_DIR_LSTM = BASE_DIR / "results" / "lstm"
RESULT_DIR_GRU = BASE_DIR / "results" / "gru"
RESULT_DIR_INFORMER = BASE_DIR / "results" / "informer"
RESULT_DIR_TCN = BASE_DIR / "results" / "tcn"
RESULT_DIR_XGB = BASE_DIR / "results" / "xgb"

RESULT_DIR_LSTM.mkdir(parents=True, exist_ok=True)
RESULT_DIR_GRU.mkdir(parents=True, exist_ok=True)
RESULT_DIR_INFORMER.mkdir(parents=True, exist_ok=True)
RESULT_DIR_TCN.mkdir(parents=True, exist_ok=True)
RESULT_DIR_XGB.mkdir(parents=True, exist_ok=True)

# ==================== 绘图配置 ====================
PLOT_CONFIG = {
    "font": ['SimHei', 'Microsoft YaHei', 'DejaVu Sans'],
    "dpi": 300
}

print(f"💻 运行设备: {DEVICE}")
print(f"✅ 配置加载完成")