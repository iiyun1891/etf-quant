import os
import joblib
import numpy as np
import pandas as pd

# 自动获取项目根路径
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUTPUT_PATH = os.path.join(PROJECT_ROOT, "output")

print("请输入模型文件名（可省略路径，默认读取 ./output/model_etf.pkl）：")
filename = input("模型路径：").strip()

# 拼接模型路径
if not filename:
    filename = os.path.join(OUTPUT_PATH, "model_etf.pkl")
elif not os.path.isabs(filename) and not os.path.exists(filename):
    filename = os.path.join(OUTPUT_PATH, filename)

# 检查文件是否存在
if not os.path.exists(filename):
    raise FileNotFoundError(f"✕ 模型文件不存在: {filename}")

# 加载模型
print(f"\n✓ 加载模型成功: {filename}")
model = joblib.load(filename)

# 检查是否支持特征重要性
if not hasattr(model, "feature_importances_"):
    raise ValueError("✕ 当前模型不支持 feature_importances_ 属性")

# 提取重要性信息
importance = model.feature_importances_
feature_names = model.feature_names_in_
sorted_idx = np.argsort(importance)[::-1]
top_n = min(30, len(feature_names))

print(f"\n✓ Top {top_n} 重要特征：")
for i in sorted_idx[:top_n]:
    print(f"{feature_names[i]:<40} : {importance[i]:.6f}")

# 可选：保存为 CSV（默认注释）
# df = pd.DataFrame({
#     "feature": feature_names,
#     "importance": importance
# }).sort_values("importance", ascending=False)
# csv_path = filename.replace(".pkl", "_importance.csv")
# df.to_csv(csv_path, index=False)
# print(f"\n✓ 特征重要性已保存至: {csv_path}")