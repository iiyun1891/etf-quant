import joblib

# 替换成你的模型路径
model_path = "/Users/x/Downloads/同步空间/Programming/可上传版本/In_Day_Trade/output/model_h20t003.pkl"

# 加载模型
model = joblib.load(model_path)

# 提取特征名
if hasattr(model, "get_booster"):
    feature_names = model.get_booster().feature_names
else:
    feature_names = model.feature_name_

# 输出特征列表
print("模型使用的特征列：")
for f in feature_names:
    print(f)