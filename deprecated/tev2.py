# tev2.py - 训练模型（兼容 hXtY 命名逻辑，无 best_ 前缀，支持自动/交互两种模式）

import os
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from xgboost import XGBClassifier
from sklearn.metrics import classification_report
import sys
import re

# ================== 处理命令行参数 ==================
if len(sys.argv) >= 4 and sys.argv[1].strip().lower() == "y":
    os.environ["IS_SERVER"] = "1"
    horizon = sys.argv[2]
    threshold = sys.argv[3]
else:
    horizon = input("HORIZON：").strip()
    threshold = input("THRESHOLD：").strip()

try:
    h = int(float(horizon))
    t = float(threshold)
except Exception as e:
    raise ValueError(f"[X] 输入格式错误: {e}")

# ================== 加载配置路径 ==================
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from config import OUTPUT_PATH

# ================== 工具函数 ==================
def load_feature_cols(path):
    with open(path, "r") as f:
        return [line.strip() for line in f if line.strip()]

def train_model(df, features, model_path, log_path):
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    df = df[df["target"].isin([0, 1])]
    df = df.sort_values("DataTimeStamp").reset_index(drop=True)

    unique_labels = df["target"].unique()
    if len(unique_labels) < 2:
        raise ValueError(f"[中止训练] 标签仅包含一个类别：{unique_labels}")

    X = df[features]
    y = df["target"]
    split_idx = int(len(df) * 0.7)
    X_train, y_train = X[:split_idx], y[:split_idx]
    X_test, y_test = X[split_idx:], y[split_idx:]

    model = XGBClassifier(
        objective='binary:logistic',
        n_estimators=300,
        max_depth=8,
        learning_rate=0.03,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_alpha=0.1,
        reg_lambda=1.0,
        min_child_weight=1,
        use_label_encoder=False,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    train_report = classification_report(y_train, y_train_pred, labels=[0, 1], zero_division=0)
    test_report = classification_report(y_test, y_test_pred, labels=[0, 1], zero_division=0)

    with open(log_path, "w") as f:
        f.write("训练集标签分布:\n")
        f.write(str(y_train.value_counts()) + "\n\n")
        f.write("测试集标签分布:\n")
        f.write(str(y_test.value_counts()) + "\n\n")
        f.write("训练集评估:\n" + train_report + "\n")
        f.write("测试集评估:\n" + test_report + "\n")

    joblib.dump(model, model_path)
    print(f"[✓] 模型已保存: {model_path}")

    plt.figure(figsize=(10, 6))
    importance = model.feature_importances_
    sorted_idx = np.argsort(importance)[::-1]
    top_n = min(30, len(features))
    plt.barh(range(top_n), importance[sorted_idx[:top_n]])
    plt.yticks(range(top_n), [features[i] for i in sorted_idx[:top_n]])
    plt.xlabel("Importance")
    plt.title("Feature Importance (Top 30)")
    plt.tight_layout()
    plt.savefig(model_path.replace(".pkl", "_importance.png"))

# ================== 主程序入口 ==================
if __name__ == "__main__":
    files = os.listdir(OUTPUT_PATH)
    pattern = r"horizon_threshold_(h\d+t\d+)\.csv"
    available = []

    for f in files:
        match = re.match(pattern, f)
        if match:
            tag = match.group(1)
            df = pd.read_csv(os.path.join(OUTPUT_PATH, f))
            h0 = int(df.iloc[0]['horizon'])
            t0 = float(df.iloc[0]['threshold'])
            available.append((h0, t0, tag))

    if not available:
        raise RuntimeError("[X] 未找到任何参数组合文件 (horizon_threshold_hXtY.csv)，请先运行 sbv2")

    print("\n[✓] 可用的参数组合：")
    for h0, t0, tag in available:
        t_clean = format(t0, '.10g')
        print(f"  - horizon={h0}, threshold={t_clean}, tag={tag}")

    tag_match = [tag for h0, t0, tag in available if h0 == h and abs(t0 - t) < 1e-8]
    if not tag_match:
        raise ValueError("[X] 输入组合未找到")
    tag = tag_match[0]

    labeled_path = os.path.join(OUTPUT_PATH, f"labeled_data_{tag}.csv")
    feature_path = os.path.join(OUTPUT_PATH, f"feature_cols_{tag}.txt")
    model_path = os.path.join(OUTPUT_PATH, f"model_{tag}.pkl")
    log_path = os.path.join(OUTPUT_PATH, f"train_log_{tag}.txt")

    if not os.path.exists(labeled_path):
        raise FileNotFoundError(f"[X] 未找到标签数据: {labeled_path}")
    if not os.path.exists(feature_path):
        raise FileNotFoundError(f"[X] 未找到特征字段: {feature_path}")

    df = pd.read_csv(labeled_path)
    features = load_feature_cols(feature_path)
    train_model(df, features, model_path, log_path)