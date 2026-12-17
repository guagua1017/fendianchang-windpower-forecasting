import json
import numpy as np

class NumpyEncoder(json.JSONEncoder):
    """用于序列化numpy数据的JSON编码器"""
    def default(self, obj):
        if isinstance(obj, (np.float32, np.float64, np.float16)):
            return float(obj)
        if isinstance(obj, (np.int32, np.int64, np.int16, np.int8)):
            return int(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)

def save_results(results, save_path):
    """保存结果到JSON文件"""
    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, cls=NumpyEncoder, ensure_ascii=False, indent=2)