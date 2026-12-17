import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 设置中文字体（解决中文显示问题）
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ============ 1. 读取数据 ============
# 请根据你的实际文件路径修改
# 假设你已经合并好了功率和气象数据
# df = pd.read_excel('你的数据文件.xlsx')

# 如果没有真实数据，可以用模拟数据演示（答辩时请替换为真实数据）
np.random.seed(42)
n_samples = 13425

# 模拟符合风电特征的数据
wind_speed = np.random.gamma(2, 4, n_samples)  # 风速，偏态分布
wind_direction = np.random.uniform(0, 360, n_samples)  # 风向
temperature = np.random.normal(-6, 10, n_samples)  # 温度
humidity = np.random.normal(42, 20, n_samples)  # 湿度
air_pressure = np.random.normal(86.58, 0.52, n_samples)  # 气压
air_density = np.random.normal(1.13, 0.05, n_samples)  # 空气密度
power = 0.5 * wind_speed ** 2 + np.random.normal(0, 2, n_samples)  # 功率
power = np.clip(power, 0, 50)  # 限制功率范围

df = pd.DataFrame({
    '风速': wind_speed,
    '风向': wind_direction,
    '温度': temperature,
    '湿度': humidity,
    '气压': air_pressure,
    '空气密度': air_density,
    '实际功率': power
})

# ============ 2. 构造风速平方特征 ============
df['风速平方'] = df['风速'] ** 2

# ============ 3. 选择8个特征（7个原始 + 风速平方）============
features = ['风速', '风向', '温度', '湿度', '气压', '空气密度', '实际功率', '风速平方']
df_corr = df[features]

# ============ 4. 计算皮尔逊相关系数 ============
corr_matrix = df_corr.corr(method='pearson')

# ============ 5. 绘制相关性热力图 ============
plt.figure(figsize=(10, 8))

# 使用自定义颜色映射（深红→白→深蓝）
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))  # 可选：遮蔽上三角

ax = sns.heatmap(
    corr_matrix,
    annot=True,           # 显示数值
    fmt='.3f',            # 保留3位小数
    cmap='RdBu_r',        # 红蓝配色
    center=0,             # 以0为中心
    square=True,          # 方形单元格
    linewidths=0.5,       # 网格线宽
    cbar_kws={'shrink': 0.8, 'label': '皮尔逊相关系数'},
    annot_kws={'size': 9}
)

# 设置标题
plt.title('八维特征相关性热力图\n（7个原始特征 + 风速平方）', fontsize=14, pad=20)

# 调整标签旋转角度（避免重叠）
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)

# 紧凑布局
plt.tight_layout()

# 保存图片（答辩用）
plt.savefig('correlation_heatmap_8features.png', dpi=300, bbox_inches='wind_speed')
plt.show()

# ============ 6. 打印详细相关性（突出风速平方）============
print("\n" + "="*50)
print("各特征与实际功率的相关系数：")
print("="*50)
power_corr = corr_matrix['实际功率'].sort_values(ascending=False)
for feat, corr_val in power_corr.items():
    print(f"  {feat:8s} : {corr_val:.4f}")

# ============ 7. 验证风速平方的必要性 ============
print("\n" + "="*50)
print("风速 vs 风速平方 对比：")
print("="*50)
print(f"  风速 与 实际功率 的相关系数: {corr_matrix.loc['风速', '实际功率']:.4f}")
print(f"  风速平方 与 实际功率 的相关系数: {corr_matrix.loc['风速平方', '实际功率']:.4f}")

# 如果风速平方的相关系数绝对值更大，说明平方特征有帮助
if abs(corr_matrix.loc['风速平方', '实际功率']) > abs(corr_matrix.loc['风速', '实际功率']):
    print("\n  ✅ 结论：风速平方与实际功率的相关性更强，构造该特征有效！")
else:
    print("\n  ⚠️ 结论：风速平方的相关系数未超过原始风速，但在非线性模型中仍有价值。")