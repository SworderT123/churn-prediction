# evaluate.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, recall_score, f1_score, roc_auc_score, classification_report, accuracy_score
import joblib

# 加载模型和预处理工具
model = joblib.load('models/churn_model.pkl')
scaler = joblib.load('models/scaler.pkl')
feature_cols = joblib.load('models/feature_columns.pkl')

# 加载原始数据
df = pd.read_csv('data/WA_Fn-UseC_-Telco-Customer-Churn.csv')
df.drop('customerID', axis=1, inplace=True)
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df['TotalCharges'].fillna(0, inplace=True)
df['Churn'] = df['Churn'].apply(lambda x: 1 if x == 'Yes' else 0)

# 特征工程
X = df.drop('Churn', axis=1)
y = df['Churn']
categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
numeric_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
X_encoded = pd.get_dummies(X, columns=categorical_cols, drop_first=True)
X_encoded = X_encoded[feature_cols]

# 划分测试集
X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y, test_size=0.3, random_state=42, stratify=y
)

# 标准化
X_test[numeric_cols] = scaler.transform(X_test[numeric_cols])

# 预测
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# 计算指标
print("=" * 60)
print("📊 模型评估报告")
print("=" * 60)
print(f"准确率 (Accuracy): {accuracy_score(y_test, y_pred):.4f}")
print(f"召回率 (Recall): {recall_score(y_test, y_pred):.4f}")
print(f"F1 分数: {f1_score(y_test, y_pred):.4f}")
print(f"AUC: {roc_auc_score(y_test, y_prob):.4f}")

print("\n混淆矩阵:")
print(confusion_matrix(y_test, y_pred))

print("\n分类报告:")
print(classification_report(y_test, y_pred))

# 计算并输出业务解读
tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
print("=" * 60)
print("📌 业务解读:")
print(f"  真正例 (正确识别流失): {tp}")
print(f"  假负例 (漏判流失): {fn}")
print(f"  假正例 (误判流失): {fp}")
print(f"  真负例 (正确识别留存): {tn}")
print("=" * 60)