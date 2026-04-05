#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from xgboost import XGBClassifier
from sklearn.metrics import classification_report
from datetime import datetime
import sys

# 添加项目根路径
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from config import OUTPUT_PATH

# ✅ 使用方向判断逻辑（glev2）

LABELED_DATA_PATH = os.path.join(OUTPUT_PATH, "labeled_data_best.csv")
FEATURE_PATH = os.path.join(OUTPUT_PATH, "feature_cols.txt")

def load_feature_cols(path):
    with open(path, "r") as f:
        return [line.strip() for line in f if line.strip()]

def format_date_range(start_date, end_date):
    return start_date.strftime("%Y%m%d") if start_date == end_date else f"{start_date.strftime('%Y%m%d')}_{end_date.strftime('%Y%m%d')}"

def train_model(df, features, model_path, log_path):
    def to_class_id(label): return {-1: 0, 0: 1, 1: 2}[label]
    def to_label(class_id): return {0: -1, 1: 0, 2: 1}[class_id]

    df = df.replace([np.inf, -np.inf], np.nan).fillna(0)
    df = df.sort_values("DataTimeStamp").reset_index(drop=True)

    X = df[features]
    y = df["target"]

    split_idx = int(len(df) * 0.7)
    X_train, y_train = X[:split_idx], y[:split_idx]
    X_test, y_test = X[split_idx:], y[split_idx:]

    y_train_class = y_train.map(to_class_id)
    y_test_class = y_test.map(to_class_id)

    # 使用 soft label 样本权重训练，调整中性类权重为 0.7（默认 1.0）
    # ========== 使用 soft label 权重 ==========
    class_weight_map = {-1: 1.0, 0: 0.7, 1: 1.0}
    sample_weight = y_train.map(class_weight_map).fillna(1.0)

    model = XGBClassifier(
        objective='multi:softprob',
        num_class=3,
        n_estimators=300,
        max_depth=8,
        learning_rate=0.03,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_alpha=0.1,
        reg_lambda=1.0,
        min_child_weight=1,
        use_label_encoder=False,
        eval_metric="mlogloss",
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train_class, sample_weight=sample_weight)

    y_train_pred = pd.Series(model.predict(X_train)).map(to_label)
    y_test_pred = pd.Series(model.predict(X_test)).map(to_label)

    train_report = classification_report(y_train, y_train_pred, labels=[-1, 0, 1], zero_division=0)
    test_report = classification_report(y_test, y_test_pred, labels=[-1, 0, 1], zero_division=0)

    with open(log_path, "w") as f:
        f.write(">>> 训练集标签分布:\n")
        f.write(str(y_train.value_counts()) + "\n\n")
        f.write(">>> 测试集标签分布:\n")
        f.write(str(y_test.value_counts()) + "\n\n")
        f.write(">>> 训练集评估:\n" + train_report + "\n")
        f.write(">>> 测试集评估:\n" + test_report + "\n")

    joblib.dump(model, model_path)
    print(f"[模型已保存] {model_path}")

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

if __name__ == "__main__":
    print("请输入起始日期（格式 YYYY-MM-DD）")
    start_str = input("起始日期：").strip()
    print("请输入结束日期（格式 YYYY-MM-DD，可留空）")
    end_str = input("结束日期：").strip()

    try:
        start_date = datetime.strptime(start_str, "%Y-%m-%d").date()
        end_date = datetime.strptime(end_str, "%Y-%m-%d").date() if end_str else start_date
    except:
        raise ValueError("日期格式错误，应为 YYYY-MM-DD")

    if not os.path.exists(LABELED_DATA_PATH):
        raise FileNotFoundError("未找到 labeled_data_best.csv，请先运行 search_best_params.py")

    if not os.path.exists(FEATURE_PATH):
        raise FileNotFoundError("未找到 feature_cols.txt")

    df = pd.read_csv(LABELED_DATA_PATH)
    feature_cols = load_feature_cols(FEATURE_PATH)
    date_tag = format_date_range(start_date, end_date)

    model_path = os.path.join(OUTPUT_PATH, f"model_best_{date_tag}.pkl")
    log_path = os.path.join(OUTPUT_PATH, f"train_log_best_{date_tag}.txt")

    train_model(df, feature_cols, model_path, log_path)