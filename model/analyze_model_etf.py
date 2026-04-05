import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime
from sklearn.metrics import classification_report
from config import OUTPUT_PATH

def to_label(class_id): return {0: -1, 1: 0, 2: 1}[class_id]

def analyze_model(model_path=None):
    if not model_path:
        today = datetime.now().strftime("%Y%m%d")
        model_path = os.path.join(OUTPUT_PATH, f"model_etf_{today}.pkl")

    log_file = model_path.replace(".pkl", ".txt")
    feature_file = model_path.replace(".pkl", "_importance.png")

    if not os.path.exists(model_path):
        print(f"[错误] 模型文件不存在: {model_path}")
        return

    print(f"✓ 加载模型: {model_path}")
    model = joblib.load(model_path)

    if hasattr(model, "feature_importances_"):
        importance = model.feature_importances_
        feature_cols = model.feature_names_in_
        print("✓ 重要特征 (Top 10):")
        top_idx = importance.argsort()[::-1][:10]
        for i in top_idx:
            print(f"{feature_cols[i]}: {importance[i]:.4f}")
    else:
        print("! 当前模型不支持 feature_importances_ 属性")

    if os.path.exists(feature_file):
        print(f"✓ 可视化特征图: {feature_file}")
        img = plt.imread(feature_file)
        plt.imshow(img)
        plt.axis('off')
        plt.show()

    if os.path.exists(log_file):
        print(f"\n 训练日志内容（节选）:")
        with open(log_file, "r") as f:
            lines = f.readlines()
            last_section = lines[-60:]  # 只展示末尾内容
            print("".join(last_section))
    else:
        print(f"[警告] 未找到日志文件: {log_file}")


if __name__ == "__main__":
    print(">>> 请输入模型文件名（默认使用当天模型）:")
    filename = input("模型文件名（如 model_etf_20250512.pkl，可空）：").strip()
    full_path = os.path.join(OUTPUT_PATH, filename) if filename else None
    analyze_model(full_path)