# streamlit_app/app.py
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# 设置页面标题
st.set_page_config(page_title="客户流失预测", layout="wide")
st.title("📊 电信客户流失预测系统")

# ---------- 加载模型和预处理工具 ----------
# 因为 app.py 在 streamlit_app 文件夹内，需要返回上一级找到 models 文件夹
model_path = '../models/churn_model.pkl'
scaler_path = '../models/scaler.pkl'
features_path = '../models/feature_columns.pkl'

if not os.path.exists(model_path):
    st.error("模型文件未找到，请确保先运行 train_model.py 训练模型！")
    st.stop()

model = joblib.load(model_path)
scaler = joblib.load(scaler_path)
feature_cols = joblib.load(features_path)

# 定义数值特征和分类特征选项（必须与训练时一致）
numeric_features = ['tenure', 'MonthlyCharges', 'TotalCharges']

categorical_options = {
    'gender': ['Female', 'Male'],
    'Partner': ['No', 'Yes'],
    'Dependents': ['No', 'Yes'],
    'PhoneService': ['No', 'Yes'],
    'MultipleLines': ['No', 'Yes', 'No phone service'],
    'InternetService': ['DSL', 'Fiber optic', 'No'],
    'OnlineSecurity': ['No', 'Yes', 'No internet service'],
    'OnlineBackup': ['No', 'Yes', 'No internet service'],
    'DeviceProtection': ['No', 'Yes', 'No internet service'],
    'TechSupport': ['No', 'Yes', 'No internet service'],
    'StreamingTV': ['No', 'Yes', 'No internet service'],
    'StreamingMovies': ['No', 'Yes', 'No internet service'],
    'Contract': ['Month-to-month', 'One year', 'Two year'],
    'PaperlessBilling': ['No', 'Yes'],
    'PaymentMethod': ['Electronic check', 'Mailed check', 'Bank transfer (automatic)', 'Credit card (automatic)']
}


# ---------- 预处理函数 ----------
def preprocess_input(gender, partner, dependents, phone_service, multiple_lines,
                     internet_service, online_security, online_backup, device_protection,
                     tech_support, streaming_tv, streaming_movies, contract,
                     paperless_billing, payment_method, tenure, monthly_charges,
                     total_charges, senior_citizen):
    input_dict = {
        'gender': gender,
        'SeniorCitizen': int(senior_citizen),
        'Partner': partner,
        'Dependents': dependents,
        'tenure': float(tenure),
        'PhoneService': phone_service,
        'MultipleLines': multiple_lines,
        'InternetService': internet_service,
        'OnlineSecurity': online_security,
        'OnlineBackup': online_backup,
        'DeviceProtection': device_protection,
        'TechSupport': tech_support,
        'StreamingTV': streaming_tv,
        'StreamingMovies': streaming_movies,
        'Contract': contract,
        'PaperlessBilling': paperless_billing,
        'PaymentMethod': payment_method,
        'MonthlyCharges': float(monthly_charges),
        'TotalCharges': float(total_charges)
    }
    df = pd.DataFrame([input_dict])

    # 独热编码
    cat_cols = [col for col in categorical_options.keys() if col != 'SeniorCitizen']
    df_encoded = pd.get_dummies(df, columns=cat_cols, drop_first=True)

    # 对齐缺失的列（防止用户输入缺少某些列）
    for col in feature_cols:
        if col not in df_encoded.columns:
            df_encoded[col] = 0
    df_encoded = df_encoded[feature_cols]  # 按训练顺序排列

    # 标准化数值列
    df_encoded[numeric_features] = scaler.transform(df_encoded[numeric_features])
    return df_encoded


# ---------- 界面布局 ----------
st.markdown("请输入客户信息，系统将自动预测其流失风险。")

# 侧边栏：数值输入
with st.sidebar:
    st.header("基础信息")
    tenure = st.number_input("在网时长 (月)", min_value=0, max_value=72, value=12)
    monthly_charges = st.number_input("月费", min_value=0.0, max_value=200.0, value=70.0)
    total_charges = st.number_input("总费用", min_value=0.0, max_value=10000.0, value=1000.0)
    senior_citizen = st.selectbox("是否老年公民", [0, 1], format_func=lambda x: "是" if x == 1 else "否")

# 主区域：分类选择
col1, col2, col3 = st.columns(3)
with col1:
    gender = st.selectbox("性别", categorical_options['gender'])
    partner = st.selectbox("是否有伴侣", categorical_options['Partner'])
    dependents = st.selectbox("是否有家属", categorical_options['Dependents'])
    phone_service = st.selectbox("电话服务", categorical_options['PhoneService'])

with col2:
    multiple_lines = st.selectbox("多线路", categorical_options['MultipleLines'])
    internet_service = st.selectbox("互联网服务", categorical_options['InternetService'])
    online_security = st.selectbox("在线安全", categorical_options['OnlineSecurity'])
    online_backup = st.selectbox("在线备份", categorical_options['OnlineBackup'])

with col3:
    device_protection = st.selectbox("设备保护", categorical_options['DeviceProtection'])
    tech_support = st.selectbox("技术支持", categorical_options['TechSupport'])
    streaming_tv = st.selectbox("流媒体电视", categorical_options['StreamingTV'])
    streaming_movies = st.selectbox("流媒体电影", categorical_options['StreamingMovies'])

col4, col5, col6 = st.columns(3)
with col4:
    contract = st.selectbox("合同类型", categorical_options['Contract'])
with col5:
    paperless_billing = st.selectbox("纸质账单", categorical_options['PaperlessBilling'])
with col6:
    payment_method = st.selectbox("付款方式", categorical_options['PaymentMethod'])

# ---------- 预测按钮 ----------
if st.button("🚀 预测流失概率", type="primary"):
    # 处理输入
    input_df = preprocess_input(
        gender, partner, dependents, phone_service, multiple_lines,
        internet_service, online_security, online_backup, device_protection,
        tech_support, streaming_tv, streaming_movies, contract,
        paperless_billing, payment_method, tenure, monthly_charges,
        total_charges, senior_citizen
    )

    # 预测
    prob = model.predict_proba(input_df)[0, 1]
    pred_class = 1 if prob >= 0.5 else 0

    # 展示结果
    st.divider()
    col_res1, col_res2 = st.columns(2)
    with col_res1:
        st.metric(label="流失概率", value=f"{prob:.2%}")
        risk_text = "🔴 高风险 (建议干预)" if pred_class == 1 else "🟢 低风险 (客户稳定)"
        st.write(f"**风险等级**: {risk_text}")
    with col_res2:
        # 进度条展示
        st.write("概率分布")
        st.progress(prob)
        st.caption(f"概率值: {prob:.4f} (阈值: 0.5)")
