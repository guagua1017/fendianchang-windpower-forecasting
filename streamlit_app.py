import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objs as go
import plotly.express as px
from datetime import datetime, timedelta
import time
import json
import os
from pathlib import Path

from model_loader import load_model, preprocess_data, predict_real
from database import *
from data_analyzer import *
import struct

st.set_page_config(page_title="风电功率预测系统", layout="wide")

# ==================== 初始化 Session State ====================
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
if "user_id" not in st.session_state:
    st.session_state.user_id = None
if "role" not in st.session_state:
    st.session_state.role = None
if "username" not in st.session_state:
    st.session_state.username = None


# ==================== 登录/注册界面 ====================
if not st.session_state.logged_in:
    st.title("🌬️ 风电功率预测系统")

    tab1, tab2 = st.tabs(["登录", "注册"])

    with tab1:
        with st.form("login_form"):
            username = st.text_input("用户名")
            password = st.text_input("密码", type="password")
            submitted = st.form_submit_button("登录")

            if submitted:
                user = verify_user(username, password)
                if user:
                    st.session_state.logged_in = True
                    st.session_state.user_id = user[0]
                    st.session_state.username = user[1]
                    st.session_state.role = user[2]
                    add_log(user[0], "登录", f"用户 {username} 登录成功")
                    st.rerun()
                else:
                    st.error("用户名或密码错误")

    with tab2:
        with st.form("register_form"):
            email = st.text_input("邮箱")
            reg_username = st.text_input("用户名")
            reg_password = st.text_input("密码", type="password")
            confirm_password = st.text_input("确认密码", type="password")
            submitted = st.form_submit_button("注册")

            if submitted:
                if reg_password != confirm_password:
                    st.error("两次密码输入不一致")
                elif add_user(email, reg_username, reg_password):
                    st.success("注册成功！请登录")
                else:
                    st.error("用户名或邮箱已存在")

    st.stop()

# ==================== 侧边栏 ====================
st.sidebar.title(f"👤 {st.session_state.username} ({st.session_state.role})")

if st.sidebar.button("🚪 退出"):
    add_log(st.session_state.user_id, "退出", f"用户 {st.session_state.username} 退出")
    for key in ["logged_in", "user_id", "role", "username"]:
        if key in st.session_state:
            del st.session_state[key]
    st.rerun()

# ==================== 页面导航 ====================
pages = ["🔮 功率预测", "📊 数据分析", "📜 预测记录", "👑 用户管理", "📋 系统日志"]
selected_page = st.sidebar.radio("导航", pages)

# ==================== 页面1：功率预测 ====================
if selected_page == "🔮 功率预测":
    st.title("🔮 风电功率预测")

    # 模型信息（已匹配你的真实模型维度）
    model_info = {
        "TCN": {"rmse": "4.69 MW", "features": "14个特征 | 精度最优", "input_dim": 14},
        "GRU": {"rmse": "4.74 MW", "features": "7个特征 | 速度最快", "input_dim": 7},
        "Informer": {"rmse": "4.75 MW", "features": "11个特征 | 长时序最稳", "input_dim": 11}
    }

    col1, col2 = st.columns([1, 2])

    with col1:
        model = st.selectbox("🤖 选择模型", ["TCN", "GRU", "Informer"])
        st.info(f"📊 RMSE: {model_info[model]['rmse']}\n📋 特征: {model_info[model]['features']}")

    with col2:
        uploaded_file = st.file_uploader("📁 上传数据文件 (CSV/Excel)", type=['csv', 'xlsx', 'xls'])
    # 数据要求
    with st.expander("📋 数据要求"):
        st.markdown("""
        **必须包含以下特征列：**
        - 风速(m/s)
        - 风向(°)
        - 空气密度(kg/m³)
        - 实际功率(MW)
        - 温度(℃) 
        - 湿度(RH) 
        - 气压(KPa) 

        **时间格式：** 日期列 + 时间列（如 2019-01-01, 00:00）
        **数据量：** 至少 96 行（1天历史数据）
        """)

    if uploaded_file:
        # 读取文件
        if uploaded_file.name.endswith('.csv'):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)

        st.success(f"✅ 已加载: {uploaded_file.name}, 共 {len(df)} 行")

        # 合并时间戳
        if '日期' in df.columns and '时间' in df.columns:
            df['时间戳'] = pd.to_datetime(df['日期'].astype(str) + ' ' + df['时间'].astype(str))

        with st.expander("📊 数据预览"):
            st.dataframe(df.head(10))
            if '时间戳' in df.columns:
                st.write(f"时间范围: {df['时间戳'].min()} ~ {df['时间戳'].max()}")

        # 加载模型
        with st.spinner("加载模型中..."):
            start_time = time.time()
            model_obj = load_model(model)
            load_time = time.time() - start_time
        st.info(f"⏱️ 模型加载耗时: {load_time * 1000:.0f} ms")

        if model_obj is None:
            st.error(f"❌ 模型 {model} 未找到")
        else:
            if st.button("🔮 开始预测", type="primary"):
                try:
                    # 预测
                    start_time = time.time()
                    with st.spinner("预处理数据..."):
                        X = preprocess_data(df, model)
                    with st.spinner("预测中..."):
                        preds = predict_real(model_obj, X, model)
                    pred_time = time.time() - start_time

                    # 获取时间
                    if '时间戳' in df.columns:
                        last_time = df['时间戳'].iloc[-1]
                    else:
                        last_time = datetime.now()

                    times = [(last_time + timedelta(minutes=15 * (i + 1))).strftime("%m-%d %H:%M") for i in range(4)]

                    # 显示结果
                    st.subheader("🔮 预测结果")
                    st.info(f"⏱️ 预测耗时: {pred_time * 1000:.0f} ms")

                    cols = st.columns(4)
                    for i, (t, p) in enumerate(zip(times, preds)):
                        cols[i].metric(t, f"{p:.2f} MW")

                    col1, col2 = st.columns(2)
                    avg_power = np.mean(preds)
                    max_power = np.max(preds)
                    col1.metric("📊 平均功率", f"{avg_power:.2f} MW")
                    col2.metric("📈 最大功率", f"{max_power:.2f} MW")

                    # 保存预测记录
                    save_prediction(st.session_state.user_id, model, uploaded_file.name,
                                    preds.tolist(), avg_power, max_power)
                    add_log(st.session_state.user_id, "预测", f"使用{model}模型预测，结果: 平均{avg_power:.2f}MW")

                    # 绘制曲线
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(
                        x=times, y=preds, mode='lines+markers',
                        name=model, line=dict(color='blue', width=2),
                        marker=dict(size=10)
                    ))
                    fig.update_layout(
                        title=f"未来1小时功率预测 - {model}",
                        xaxis_title="时间",
                        yaxis_title="功率 (MW)",
                        height=400
                    )
                    st.plotly_chart(fig, use_container_width=True)

                    # 导出结果
                    result_df = pd.DataFrame({
                        '时间': times,
                        '预测功率(MW)': preds
                    })
                    csv = result_df.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        label="📥 下载预测结果 (CSV)",
                        data=csv,
                        file_name=f"prediction_{model}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                        mime="text/csv"
                    )

                except Exception as e:
                    st.error(f"预测失败: {str(e)}")

# ==================== 页面2：数据分析 ====================
elif selected_page == "📊 数据分析":
    st.title("📊 数据分析")

    uploaded_file = st.file_uploader("上传数据文件 (CSV/Excel)", type=['csv', 'xlsx', 'xls'])

    if uploaded_file:
        if uploaded_file.name.endswith('.csv'):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)

        # 基础信息
        st.subheader("📋 数据概览")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("总行数", len(df))
        col2.metric("总列数", len(df.columns))
        col3.metric("缺失值总数", df.isnull().sum().sum())
        col4.metric("数据类型数", len(df.dtypes.unique()))

        # 统计信息
        st.subheader("📊 功率统计")
        stats = analyze_data(df)

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("最小值", f"{stats['min']:.2f} MW")
        col2.metric("最大值", f"{stats['max']:.2f} MW")
        col3.metric("均值", f"{stats['mean']:.2f} MW")
        col4.metric("中位数", f"{stats['median']:.2f} MW")

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("标准差", f"{stats['std']:.2f} MW")
        col2.metric("方差", f"{stats['var']:.2f}")
        col3.metric("偏度", f"{stats['skewness']:.3f}")
        col4.metric("峰度", f"{stats['kurtosis']:.3f}")

        # 缺失值
        if stats['missing']:
            st.subheader("⚠️ 缺失值统计")
            missing_df = pd.DataFrame([
                {'列名': col, '缺失数量': info['count'], '占比(%)': f"{info['pct']:.2f}%"}
                for col, info in stats['missing'].items()
            ])
            st.dataframe(missing_df)
        else:
            st.success("✅ 无缺失值")

        # 功率区间分布
        st.subheader("📈 功率区间分布")
        st.write(f"零功率占比: {stats['zero_pct']:.2f}%")
        st.write(f"低功率(0-5MW)占比: {stats['low_pct']:.2f}%")
        st.write(f"高功率(>30MW)占比: {stats['high_pct']:.2f}%")

        fig = plot_power_distribution(stats)
        st.plotly_chart(fig, use_container_width=True)

        # 相关性热力图
        st.subheader("🔥 相关性热力图")
        feature_cols = [col for col in df.columns if col not in ['日期', '时间', '时间戳']]
        if len(feature_cols) > 1:
            fig = plot_correlation_heatmap(df, feature_cols)
            st.plotly_chart(fig, use_container_width=True)

        # 风速-功率散点图
        if '风速(m/s)' in df.columns:
            st.subheader("💨 风速-功率关系")
            fig = plot_wind_power_scatter(df)
            if fig:
                st.plotly_chart(fig, use_container_width=True)

        # 时间序列图
        st.subheader("📉 功率时间序列")
        fig = plot_power_time_series(df)
        st.plotly_chart(fig, use_container_width=True)

# ==================== 页面3：预测记录 ====================
elif selected_page == "📜 预测记录":
    st.title("📜 历史预测记录")

    # 管理员：显示删除按钮
    if st.session_state.role == "admin":
        col1, col2 = st.columns([3, 1])
        with col2:
            pred_count = get_predictions_count()
            st.write(f"共 {pred_count} 条记录")
            if st.button("🗑️ 清空所有记录", type="secondary"):
                st.session_state.confirm_delete = True

        # 确认删除弹窗
        if st.session_state.get("confirm_delete", False):
            st.warning("⚠️ 确定要删除所有预测记录吗？此操作不可恢复！")
            col1, col2 = st.columns(2)
            with col1:
                if st.button("✅ 确认删除"):
                    delete_all_predictions()
                    st.session_state.confirm_delete = False
                    st.success("已删除所有记录")
                    st.rerun()
            with col2:
                if st.button("❌ 取消"):
                    st.session_state.confirm_delete = False
                    st.rerun()

        # ==================== 新增：清理旧数据 ====================
        st.markdown("---")
        with st.expander("🗑️ 清理旧数据"):
            st.info("删除指定天数前的预测记录，释放数据库空间")
            col1, col2 = st.columns([1, 2])
            with col1:
                clean_days = st.number_input("删除几天前的数据", min_value=30, value=90, step=30, key="clean_days")
            with col2:
                if st.button("执行清理", type="secondary"):
                    count = delete_old_predictions(clean_days)
                    if count > 0:
                        st.success(f"✅ 已删除 {count} 条 {clean_days} 天前的预测记录")
                        add_log(st.session_state.user_id, "清理数据", f"删除了 {count} 条 {clean_days} 天前的预测记录")
                        st.rerun()
                    else:
                        st.info(f"没有 {clean_days} 天前的预测记录")
        st.markdown("---")

    predictions = get_user_predictions(st.session_state.user_id)

    if predictions:
        for pred in predictions:
            record_id = pred[0]
            model_name = pred[1]
            created_at = pred[6]

            # 修复时间显示
            if isinstance(created_at, str):
                try:
                    created_at = datetime.fromisoformat(created_at.replace(' ', 'T'))
                except:
                    pass

            # 格式化时间
            if hasattr(created_at, 'strftime'):
                time_str = created_at.strftime("%Y-%m-%d %H:%M:%S")
            else:
                time_str = str(created_at)

            with st.expander(f"📅 {time_str} - {model_name}模型"):
                # 兼容两种格式：字符串用 json.loads，列表直接用
                if isinstance(pred[3], str):
                    preds = json.loads(pred[3])
                else:
                    preds = pred[3]

                times = [f"+{i * 15}分钟" for i in range(len(preds))]

                avg_power = pred[4]
                max_power = pred[5]

                col1, col2, col3 = st.columns([2, 2, 1])
                with col1:
                    st.write(f"📁 文件: {pred[2]}")
                with col2:
                    st.write(f"📊 平均功率: {avg_power:.2f} MW")
                with col3:
                    if st.session_state.role == "admin":
                        if st.button("🗑️", key=f"del_{record_id}"):
                            delete_prediction(record_id)
                            st.rerun()

                fig = go.Figure()
                fig.add_trace(go.Scatter(x=times, y=preds, mode='lines+markers', name='预测值'))
                fig.update_layout(height=300)
                st.plotly_chart(fig, use_container_width=True, key=f"pred_chart_{model_name}_{record_id}")

                # 导出
                result_df = pd.DataFrame({'时间': times, '预测功率(MW)': preds})
                csv = result_df.to_csv(index=False).encode('utf-8')
                st.download_button("📥 导出", csv, f"prediction_{record_id}.csv", "text/csv", key=f"export_{record_id}")
    else:
        st.info("暂无预测记录")

# ==================== 页面4：用户管理（管理员） ====================
elif selected_page == "👑 用户管理":
    if st.session_state.role != "admin":
        st.error("⚠️ 需要管理员权限")
        st.stop()

    st.title("👑 用户管理")

    # ==================== 新增：用户搜索 ====================
    st.subheader("🔍 用户搜索")
    col1, col2 = st.columns([3, 1])
    with col1:
        search_keyword = st.text_input("输入用户名或邮箱搜索", placeholder="支持模糊搜索...", key="user_search")
    with col2:
        if st.button("刷新列表"):
            st.rerun()

    if search_keyword:
        users = search_users(search_keyword)
        st.caption(f"找到 {len(users)} 个用户")
    else:
        users = get_all_users()

    # ==================== 新增：重置密码 ====================
    with st.expander("🔧 重置用户密码"):
        st.info("为用户重置密码，用户忘记密码时使用")

        normal_users = [u for u in users if u[3] != "admin"]
        if normal_users:
            user_options = {f"{u[2]} (ID:{u[0]})": u[0] for u in normal_users}
            selected_user = st.selectbox("选择用户", list(user_options.keys()), key="reset_user")
            new_password = st.text_input("新密码", type="password", key="new_password")
            confirm_password = st.text_input("确认密码", type="password", key="confirm_password")

            if st.button("重置密码"):
                if not new_password:
                    st.error("请输入新密码")
                elif new_password != confirm_password:
                    st.error("两次输入的密码不一致")
                elif len(new_password) < 4:
                    st.error("密码长度至少4位")
                else:
                    reset_user_password(user_options[selected_user], new_password)
                    add_log(st.session_state.user_id, "重置密码", f"重置了用户 {selected_user} 的密码")
                    st.success(f"用户 {selected_user} 的密码已重置")
        else:
            st.info("没有普通用户")

    if users:
        # 显示用户列表
        user_data = []
        for u in users:
            user_data.append({
                "ID": u[0],
                "邮箱": u[1],
                "用户名": u[2],
                "角色": "👑 管理员" if u[3] == "admin" else "👤 普通用户",
                "注册时间": u[4]
            })

        st.dataframe(pd.DataFrame(user_data), use_container_width=True)

        # 统计信息
        col1, col2, col3 = st.columns(3)
        total_users = len(users)
        admin_count = len([u for u in users if u[3] == "admin"])
        user_count = total_users - admin_count
        col1.metric("总用户数", total_users)
        col2.metric("管理员数", admin_count)
        col3.metric("普通用户数", user_count)

        st.markdown("---")
        st.subheader("🗑️ 删除用户")

        col1, col2 = st.columns([1, 2])
        with col1:
            normal_users_del = [u for u in users if u[3] != "admin" and u[0] != 1]
            if normal_users_del:
                user_options_del = {f"{u[2]} (ID:{u[0]})": u[0] for u in normal_users_del}
                selected_user_display = st.selectbox("选择要删除的用户", list(user_options_del.keys()), key="del_user")
                selected_user_id = user_options_del[selected_user_display]

                target_user = get_user_by_id(selected_user_id)
                if target_user:
                    st.warning(f"⚠️ 即将删除用户：{target_user[2]} (邮箱: {target_user[1]})")
                    st.caption("删除后将同时清除该用户的所有预测记录和日志")

                    if st.button("🗑️ 确认删除", type="secondary"):
                        delete_user(selected_user_id)
                        add_log(st.session_state.user_id, "删除用户", f"删除了用户 {target_user[2]} (ID:{selected_user_id})")
                        st.success(f"用户 {target_user[2]} 已删除")
                        st.rerun()
            else:
                st.info("没有可删除的普通用户")

        with col2:
            total_predictions = get_predictions_count()
            st.metric("总预测记录数", total_predictions)

        # 修改用户权限
        with st.expander("🔧 修改用户权限"):
            other_users = [u for u in users if u[0] != st.session_state.user_id]
            if other_users:
                user_options_perm = {f"{u[2]} (ID:{u[0]}) - 当前角色: {'管理员' if u[3] == 'admin' else '普通用户'}": u for u in other_users}
                selected_perm_display = st.selectbox("选择用户", list(user_options_perm.keys()), key="perm_select")
                selected_perm_user = user_options_perm[selected_perm_display]

                new_role = "admin" if selected_perm_user[3] == "user" else "user"
                new_role_display = "管理员" if new_role == "admin" else "普通用户"

                if st.button(f"修改为 {new_role_display}"):
                    update_user_role(selected_perm_user[0], new_role)
                    add_log(st.session_state.user_id, "修改权限", f"修改用户 {selected_perm_user[2]} 权限为 {new_role_display}")
                    st.success(f"用户 {selected_perm_user[2]} 权限已修改为 {new_role_display}")
                    st.rerun()
            else:
                st.info("没有其他用户")
    else:
        st.info("暂无用户")

# ==================== 页面5：系统日志（管理员） ====================
elif selected_page == "📋 系统日志":
    if st.session_state.role != "admin":
        st.error("⚠️ 需要管理员权限")
        st.stop()

    st.title("📋 系统日志")

    # ==================== 新增：数据备份与恢复 ====================
    with st.expander("💾 数据备份与恢复"):
        tab1, tab2 = st.tabs(["📀 备份", "🔄 恢复"])

        with tab1:
            col1, col2 = st.columns([1, 2])
            with col1:
                if st.button("立即备份", type="primary"):
                    backup_file, size_kb = backup_database()
                    st.success(f"✅ 备份成功！")
                    st.caption(f"文件: {backup_file.name}")
                    st.caption(f"大小: {size_kb:.1f} KB")
                    add_log(st.session_state.user_id, "数据备份", f"创建备份 {backup_file.name}")
            with col2:
                st.info("定期备份可防止数据丢失，建议每周备份一次")

        with tab2:
            backups = list_backups()
            if backups:
                backup_options = {}
                for b in backups:
                    size_kb = b.stat().st_size / 1024
                    mtime = datetime.fromtimestamp(b.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
                    backup_options[f"{b.name} ({size_kb:.1f} KB) - {mtime}"] = b

                selected_backup = st.selectbox("选择要恢复的备份文件", list(backup_options.keys()))

                col1, col2 = st.columns(2)
                with col1:
                    if st.button("恢复数据", type="secondary"):
                        st.session_state.confirm_restore = True
                with col2:
                    if st.button("删除备份"):
                        delete_backup(backup_options[selected_backup])
                        st.success("备份文件已删除")
                        st.rerun()

                if st.session_state.get("confirm_restore", False):
                    st.warning("⚠️ 恢复数据会覆盖当前所有数据，此操作不可逆！")
                    col1, col2 = st.columns(2)
                    with col1:
                        if st.button("✅ 确认恢复"):
                            restore_backup(backup_options[selected_backup])
                            add_log(st.session_state.user_id, "数据恢复", f"从备份恢复")
                            st.success("数据已恢复，请重新登录")
                            st.session_state.confirm_restore = False
                            st.rerun()
                    with col2:
                        if st.button("❌ 取消"):
                            st.session_state.confirm_restore = False
                            st.rerun()
            else:
                st.info("暂无备份文件，请先创建备份")

    st.markdown("---")

    logs = get_logs(200)

    if logs:
        log_data = []
        for l in logs:
            log_data.append({
                "时间": l[4],
                "用户": l[1] if l[1] else "系统",
                "操作": l[2],
                "详情": l[3]
            })
        st.dataframe(pd.DataFrame(log_data), use_container_width=True)
    else:
        st.info("暂无日志")