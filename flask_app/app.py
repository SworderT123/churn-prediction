from flask import Flask, request, render_template, send_file
import pandas as pd
import numpy as np
import joblib
import os

app = Flask(__name__)

# 加载模型
model = joblib.load('../models/churn_model.pkl')
scaler = joblib.load('../models/scaler.pkl')
feature_cols = joblib.load('../models/feature_columns.pkl')

numeric_features = ['SeniorCitizen', 'tenure', 'MonthlyCharges', 'TotalCharges']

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
    cat_cols = [col for col in categorical_options.keys() if col != 'SeniorCitizen']
    df_encoded = pd.get_dummies(df, columns=cat_cols, drop_first=True)
    for col in feature_cols:
        if col not in df_encoded.columns:
            df_encoded[col] = 0
    df_encoded = df_encoded[feature_cols]
    df_encoded[numeric_features] = scaler.transform(df_encoded[numeric_features])
    return df_encoded


@app.route('/')
def index():
    return render_template('index.html', options=categorical_options)


@app.route('/predict', methods=['POST'])
def predict():
    gender = request.form['gender']
    partner = request.form['partner']
    dependents = request.form['dependents']
    phone_service = request.form['phone_service']
    multiple_lines = request.form['multiple_lines']
    internet_service = request.form['internet_service']
    online_security = request.form['online_security']
    online_backup = request.form['online_backup']
    device_protection = request.form['device_protection']
    tech_support = request.form['tech_support']
    streaming_tv = request.form['streaming_tv']
    streaming_movies = request.form['streaming_movies']
    contract = request.form['contract']
    paperless_billing = request.form['paperless_billing']
    payment_method = request.form['payment_method']
    tenure = request.form['tenure']
    monthly_charges = request.form['monthly_charges']
    total_charges = request.form['total_charges']
    senior_citizen = request.form['senior_citizen']

    input_df = preprocess_input(
        gender, partner, dependents, phone_service, multiple_lines,
        internet_service, online_security, online_backup, device_protection,
        tech_support, streaming_tv, streaming_movies, contract,
        paperless_billing, payment_method, tenure, monthly_charges,
        total_charges, senior_citizen
    )
    prob = model.predict_proba(input_df)[0, 1]
    pred = 1 if prob >= 0.5 else 0
    risk = '高风险' if pred == 1 else '低风险'
    return render_template('result.html', probability=prob, risk=risk, pred=pred)


# ========== 批量预测功能 ==========
@app.route('/upload', methods=['POST'])
def upload():
    if 'file' not in request.files:
        return '没有上传文件', 400
    file = request.files['file']
    if file.filename == '':
        return '文件名为空', 400
    if not file.filename.endswith('.csv'):
        return '请上传 CSV 文件', 400

    df = pd.read_csv(file)

    results = []
    for idx, row in df.iterrows():
        try:
            input_df = preprocess_input(
                row['gender'], row['Partner'], row['Dependents'],
                row['PhoneService'], row['MultipleLines'], row['InternetService'],
                row['OnlineSecurity'], row['OnlineBackup'], row['DeviceProtection'],
                row['TechSupport'], row['StreamingTV'], row['StreamingMovies'],
                row['Contract'], row['PaperlessBilling'], row['PaymentMethod'],
                row['tenure'], row['MonthlyCharges'], row['TotalCharges'],
                row['SeniorCitizen']
            )
            prob = model.predict_proba(input_df)[0, 1]
            pred = 1 if prob >= 0.5 else 0
            results.append({
                'index': idx,
                '流失概率': round(prob, 4),
                '预测标签': '高风险' if pred == 1 else '低风险'
            })
        except Exception as e:
            results.append({
                'index': idx,
                '流失概率': None,
                '预测标签': f'错误: {str(e)}'
            })

    result_df = df.copy()
    result_df['流失概率'] = [r['流失概率'] for r in results]
    result_df['预测标签'] = [r['预测标签'] for r in results]

    table_html = result_df.to_html(classes='table', index=False)
    temp_csv_path = 'temp_predictions.csv'
    result_df.to_csv(temp_csv_path, index=False)

    return render_template('upload_result.html', table=table_html, download_file=temp_csv_path)


@app.route('/download/<filename>')
def download(filename):
    return send_file(filename, as_attachment=True)

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import base64
import io


@app.route('/feature_importance')
def feature_importance():
    # 获取系数
    coef = model.coef_[0]
    imp_df = pd.DataFrame({
        'feature': feature_cols,
        'coefficient': coef
    })
    # 按绝对值排序，取前20
    imp_df = imp_df.sort_values('coefficient', key=abs, ascending=False).head(20)

    # 生成条形图
    plt.figure(figsize=(10, 8))
    colors = ['red' if c > 0 else 'green' for c in imp_df['coefficient']]
    plt.barh(imp_df['feature'], imp_df['coefficient'], color=colors)
    plt.xlabel('系数 (Coefficient)')
    plt.title('Top 20 特征重要性\n红色=增加流失风险，绿色=降低流失风险')
    plt.tight_layout()

    # 转为 base64 图片
    img = io.BytesIO()
    plt.savefig(img, format='png', dpi=100)
    img.seek(0)
    plot_url = base64.b64encode(img.getvalue()).decode()
    plt.close()

    # 同时返回表格数据
    table_data = imp_df.to_dict('records')

    return render_template('feature_importance.html', plot_url=plot_url, table_data=table_data)

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)