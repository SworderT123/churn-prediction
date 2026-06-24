import joblib
import pandas as pd

# 加载模型和特征列
model = joblib.load('models/churn_model.pkl')
feature_cols = joblib.load('models/feature_columns.pkl')

# 获取系数
coef = model.coef_[0]

# 创建 DataFrame 并排序
coef_df = pd.DataFrame({
    'feature': feature_cols,
    'coefficient': coef
}).sort_values('coefficient', key=abs, ascending=False)

# 显示 Top 15
print("=" * 60)
print("逻辑回归系数 Top 15（绝对值越大，影响越大）")
print("=" * 60)
for i, row in coef_df.head(15).iterrows():
    direction = "⬆️ 增加流失" if row['coefficient'] > 0 else "⬇️ 降低流失"
    print(f"{row['feature']}: {row['coefficient']:.4f} ({direction})")
print("=" * 60)

# 查看所有与合同、时长、月费相关的系数
print("\n📌 关键特征系数（合同、时长、月费）:")
print("-" * 40)
target_features = ['Contract_Month-to-month', 'Contract_One year', 'Contract_Two year',
                   'tenure', 'MonthlyCharges', 'TotalCharges']
for f in target_features:
    if f in feature_cols:
        val = coef[feature_cols.index(f)]
        print(f"{f}: {val:.4f}")