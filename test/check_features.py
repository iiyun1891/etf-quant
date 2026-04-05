#模型特征检查脚本
import joblib

# 使用相对路径从 test/ 向上一级访问 output/
model_path = '../output/model_h20t004.pkl'

# 加载模型
model = joblib.load(model_path)

# 提取特征名
try:
    booster = model.get_booster()
    feature_names = booster.feature_names
except AttributeError:
    feature_names = model.feature_names

print(f"[模型特征数量] {len(feature_names)}")
print("[特征名列表]:")
for name in feature_names:
    print(name)