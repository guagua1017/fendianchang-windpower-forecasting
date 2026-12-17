import pandas as pd
import numpy as np
import plotly.graph_objs as go
import plotly.express as px
from sklearn.preprocessing import MinMaxScaler


def analyze_data(df, target_col='实际功率(MW)'):
    """分析数据并返回统计信息和图表"""

    power = df[target_col].dropna().values
    stats = {}

    # 基本统计量
    stats['count'] = len(power)
    stats['min'] = float(np.min(power))
    stats['max'] = float(np.max(power))
    stats['mean'] = float(np.mean(power))
    stats['median'] = float(np.median(power))
    stats['std'] = float(np.std(power))
    stats['var'] = float(np.var(power))

    # 分位数
    stats['q1'] = float(np.percentile(power, 25))
    stats['q3'] = float(np.percentile(power, 75))
    stats['iqr'] = stats['q3'] - stats['q1']

    # 偏度和峰度
    from scipy import stats as sp_stats
    stats['skewness'] = float(sp_stats.skew(power))
    stats['kurtosis'] = float(sp_stats.kurtosis(power))

    # 缺失值统计
    missing_stats = {}
    for col in df.columns:
        missing_count = df[col].isnull().sum()
        if missing_count > 0:
            missing_stats[col] = {'count': missing_count, 'pct': missing_count / len(df) * 100}
    stats['missing'] = missing_stats

    # 功率区间分布
    bins = [0, 5, 10, 15, 20, 25, 30, 35, 40, 50]
    labels = ['0-5', '5-10', '10-15', '15-20', '20-25', '25-30', '30-35', '35-40', '40-50']
    counts = []
    for i in range(len(bins) - 1):
        counts.append(np.sum((power >= bins[i]) & (power < bins[i + 1])))
    stats['power_distribution'] = {'labels': labels, 'counts': counts}

    # 零功率和低功率占比
    stats['zero_pct'] = np.sum(power == 0) / len(power) * 100
    stats['low_pct'] = np.sum((power > 0) & (power < 5)) / len(power) * 100
    stats['high_pct'] = np.sum(power > 30) / len(power) * 100

    return stats


def plot_correlation_heatmap(df, feature_cols):
    """绘制相关性热力图"""
    corr = df[feature_cols].corr()

    fig = go.Figure(data=go.Heatmap(
        z=corr.values,
        x=corr.columns,
        y=corr.columns,
        colorscale='RdBu',
        zmin=-1, zmax=1,
        text=corr.values.round(2),
        texttemplate='%{text}',
        textfont={"size": 10}
    ))
    fig.update_layout(
        title="特征相关性热力图",
        width=700,
        height=600,
        xaxis_title="特征",
        yaxis_title="特征"
    )
    return fig


def plot_power_distribution(stats):
    """绘制功率分布图"""
    labels = stats['power_distribution']['labels']
    counts = stats['power_distribution']['counts']

    fig = go.Figure(data=go.Bar(
        x=labels,
        y=counts,
        marker_color='steelblue',
        text=counts,
        textposition='auto'
    ))
    fig.update_layout(
        title="功率区间分布",
        xaxis_title="功率 (MW)",
        yaxis_title="样本数",
        height=400
    )
    return fig


def plot_wind_power_scatter(df):
    """绘制风速-功率散点图"""
    if '风速(m/s)' in df.columns and '实际功率(MW)' in df.columns:
        fig = go.Figure(data=go.Scatter(
            x=df['风速(m/s)'],
            y=df['实际功率(MW)'],
            mode='markers',
            marker=dict(size=3, color='steelblue', opacity=0.5)
        ))
        fig.update_layout(
            title="风速-功率散点图",
            xaxis_title="风速 (m/s)",
            yaxis_title="功率 (MW)",
            height=400
        )
        return fig
    return None


def plot_power_time_series(df, n_points=500):
    """绘制功率时间序列图"""
    power = df['实际功率(MW)'].values[:n_points]

    fig = go.Figure(data=go.Scatter(
        y=power,
        mode='lines',
        line=dict(color='steelblue', width=1),
        fill='tozeroy',
        name='功率'
    ))
    fig.update_layout(
        title=f"功率时间序列（前{n_points}点）",
        xaxis_title="时间步",
        yaxis_title="功率 (MW)",
        height=400
    )
    return fig