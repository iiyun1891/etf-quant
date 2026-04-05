import os
import joblib

# 当前脚本所在目录
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))

# 模型路径，跳到output目录
MODEL_PATH = os.path.join(CURRENT_DIR, '..', 'output', 'model_etf.pkl')
MODEL_PATH = os.path.abspath(MODEL_PATH)  # 绝对路径标准化

#加载模型
print(f"[DEBUG] 正在加载模型: {MODEL_PATH}")
model = joblib.load(MODEL_PATH)

# 提取特征名
try:
    FEATURE_LIST = model.get_booster().feature_names
except:
    raise ValueError("模型中未包含特征名，请检查训练保存方式")

print(FEATURE_LIST)