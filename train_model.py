# train_model.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix, classification_report
import joblib
import matplotlib.pyplot as plt
import os

# 创建 models 目录（如果不存在）
os.makedirs('models', exist_ok=True)

print("=" * 50)
print("开始训练客户流失预测模型")
print("=" * 50)

# ------------------- 1. 加载数据 -------------------
df = pd.read_csv('data/WA_Fn-UseC_-Telco-Customer-Churn.csv')
print(f"原始数据形状: {df.shape}")

# 删除 customerID（无预测价值）
df.drop('customerID', axis=1, inplace=True)

# 处理 TotalCharges 中的空字符串
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df['TotalCharges'].fillna(0, inplace=True)

# 将目标变量 Churn 转为 0/1
df['Churn'] = df['Churn'].apply(lambda x: 1 if x == 'Yes' else 0)
print(f"流失客户占比: {df['Churn'].mean():.2%}")

# ------------------- 2. 特征工程 -------------------
X = df.drop('Churn', axis=1)
y = df['Churn']

# 分类特征和数值特征
categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
numeric_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
print(f"分类特征: {len(categorical_cols)} 个")
print(f"数值特征: {len(numeric_cols)} 个")

# 独热编码（drop_first 避免共线性）
X_encoded = pd.get_dummies(X, columns=categorical_cols, drop_first=True)
print(f"独热编码后特征数: {X_encoded.shape[1]}")

# 保存特征列名
feature_columns = X_encoded.columns.tolist()
joblib.dump(feature_columns, 'models/feature_columns.pkl')

# ------------------- 3. 划分数据集 -------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y, test_size=0.3, random_state=42, stratify=y
)
print(f"训练集: {X_train.shape[0]} 条, 测试集: {X_test.shape[0]} 条")

# ------------------- 4. 标准化数值特征 -------------------
scaler = StandardScaler()
X_train[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])
X_test[numeric_cols] = scaler.transform(X_test[numeric_cols])
joblib.dump(scaler, 'models/scaler.pkl')

# ------------------- 5. 训练模型 -------------------
print("训练逻辑回归模型...")
model = LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42)
model.fit(X_train, y_train)
joblib.dump(model, 'models/churn_model.pkl')
print("模型已保存到 models/churn_model.pkl")

# ------------------- 6. 模型评估 -------------------
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

acc = accuracy_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_prob)

print("\n" + "=" * 50)
print("模型评估结果")
print("=" * 50)
print(f"准确率 (Accuracy): {acc:.4f}")
print(f"AUC: {auc:.4f}")
print("\n分类报告:")
print(classification_report(y_test, y_pred))
print("\n混淆矩阵:")
print(confusion_matrix(y_test, y_pred))

# ------------------- 7. 特征重要性 -------------------
coef = model.coef_[0]
imp_df = pd.DataFrame({'feature': feature_columns, 'coefficient': coef})
imp_df = imp_df.sort_values('coefficient', key=abs, ascending=False)

print("\n" + "=" * 50)
print("Top 10 重要特征")
print("=" * 50)
for i, row in imp_df.head(10).iterrows():
    direction = "增加流失" if row['coefficient'] > 0 else "降低流失"
    print(f"{row['feature']}: {row['coefficient']:.4f} ({direction})")

# 绘制特征重要性图
plt.figure(figsize=(10, 8))
top_features = imp_df.head(20)
colors = ['red' if c > 0 else 'green' for c in top_features['coefficient']]
plt.barh(top_features['feature'], top_features['coefficient'], color=colors)
plt.xlabel('系数 (Coefficient)')
plt.title('Top 20 特征重要性 (红色=增加流失, 绿色=降低流失)')
plt.tight_layout()
plt.savefig('feature_importance.png')
print("\n特征重要性图已保存为 feature_importance.png")
print("=" * 50)
print("训练完成！")