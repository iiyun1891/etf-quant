#!/usr/bin/python
# -*- coding: UTF-8 -*-

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
import joblib
from tqdm import tqdm
from datetime import datetime, timedelta
from xgboost import XGBClassifier
from sklearn.metrics import classification_report
import matplotlib.pyplot as plt
import warnings

from config import OUTPUT_PATH
from deprecated.preprocess_old import preprocess_data
from feature_engineering.base_features_etf import add_base_features_etf
from feature_engineering.rolling_features_etf import add_rolling_features_etf
from label_generator import generate_label_etf

warnings.filterwarnings("ignore")

def format_date_str(start_date, end_date):
    return start_date.strftime('%Y%m%d') if start_date == end_date else f"{start_date.strftime('%Y%m%d')}_{end_date.strftime('%Y%m%d')}"

def evaluate_label_distribution(df):
    print("[标签分布]")
    print(df["target"].value_counts(dropna=False))
    print(df["target"].value_counts(normalize=True))

def train_model_etf(df: pd.DataFrame, model_path: str, log_file_path: str, feature_save_path: str):
    def to_class_id(label): return {-1: 0, 0: 1, 1: 2}[label]
    def to_label(class_id): return {0: -1, 1: 0, 2: 1}[class_id]

    exclude_cols = ["SecurityID", "ExchangeID", "DataTimeStamp", "target"]
    feature_cols = [col for col in df.columns if col not in exclude_cols]

    if not feature_cols:
        raise ValueError("[错误] 未提取到任何有效特征")

    with open(feature_save_path, "w") as f:
        for feat in feature_cols:
            f.write(f"{feat}\n")

    df = df.replace([np.inf, -np.inf], np.nan).fillna(0)
    df = df.sort_values("DataTimeStamp").reset_index(drop=True)
    if df.empty:
        raise ValueError("[错误] 输入数据为空，无法训练！")

    print(f">>> 共使用 {len(feature_cols)} 个特征")
    print(">>> 示例字段:", feature_cols[:5])

    split_idx = int(len(df) * 0.7)
    X_train, y_train = df[feature_cols][:split_idx], df["target"][:split_idx]
    X_test, y_test = df[feature_cols][split_idx:], df["target"][split_idx:]

    print(">>> 训练集标签分布:")
    print(y_train.value_counts())
    print(">>> 测试集标签分布:")
    print(y_test.value_counts())

    with open(log_file_path, "w") as f:
        f.write(">>> 训练集标签分布:\n")
        f.write(str(y_train.value_counts()) + "\n\n")
        f.write(">>> 测试集标签分布:\n")
        f.write(str(y_test.value_counts()) + "\n\n")

    y_train_class = y_train.map(to_class_id)
    y_test_class = y_test.map(to_class_id)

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

    print(">>> 正在训练模型...")
    with tqdm(total=model.get_params()['n_estimators'], desc="训练进度", ncols=80) as pbar:
        model.fit(X_train, y_train_class)
        pbar.update(model.get_params()['n_estimators'])

    y_train_pred = pd.Series(model.predict(X_train)).map(to_label)
    y_test_pred = pd.Series(model.predict(X_test)).map(to_label)

    train_report = classification_report(y_train, y_train_pred, labels=[-1, 0, 1], zero_division=0)
    test_report = classification_report(y_test, y_test_pred, labels=[-1, 0, 1], zero_division=0)

    print(">>> 训练集评估:\n", train_report)
    print(">>> 测试集评估:\n", test_report)

    with open(log_file_path, "a") as f:
        f.write(">>> 训练集评估:\n" + train_report + "\n")
        f.write(">>> 测试集评估:\n" + test_report + "\n")
        f.write(f">>> 模型已保存至: {model_path}\n")

    joblib.dump(model, model_path)
    print(f">>> 模型已保存至: {model_path}")

    plt.figure(figsize=(10, 6))
    importance = model.feature_importances_
    sorted_idx = np.argsort(importance)[::-1]
    top_n = min(30, len(feature_cols))
    plt.barh(range(top_n), importance[sorted_idx[:top_n]])
    plt.yticks(range(top_n), [feature_cols[i] for i in sorted_idx[:top_n]])
    plt.xlabel("Importance")
    plt.title("Feature Importance (Top 30)")
    plt.tight_layout()
    plt.savefig(model_path.replace(".pkl", "_importance.png"))

    return model_path

if __name__ == '__main__':
    print("请输入起始日期（格式 YYYY-MM-DD）")
    start_str = input("起始日期：").strip()
    print("如为单日训练，结束日期可留空")
    end_str = input("结束日期（可空）：").strip()

    try:
        start_date = datetime.strptime(start_str, "%Y-%m-%d").date()
        end_date = datetime.strptime(end_str, "%Y-%m-%d").date() if end_str else start_date
    except:
        raise ValueError("[错误] 日期格式错误，应为 YYYY-MM-DD")

    if start_date > end_date:
        raise ValueError("[错误] 起始日期不能晚于结束日期")

    date_str = format_date_str(start_date, end_date)
    os.makedirs(OUTPUT_PATH, exist_ok=True)

    threshold_list = [0.00005, 0.0001, 0.0002, 0.0003, 0.0005, 0.0007, 0.001, 0.0015]
    horizon_list = [3, 5, 8, 10, 12, 15, 20]

    all_data = []
    curr = start_date
    while curr <= end_date:
        date_str_ = curr.strftime("%Y%m%d") + "_A"
        folder_path = os.path.join("/data1/parsed_data/ETF", date_str_)
        if not os.path.isdir(folder_path):
            print(f"[跳过] 不存在目录: {folder_path}")
            curr += timedelta(days=1)
            continue
        for file in os.listdir(folder_path):
            if file.endswith("_snapshot.csv"):
                df = pd.read_csv(os.path.join(folder_path, file))
                if not df.empty:
                    df = preprocess_data(df)
                    df = add_base_features_etf(df)
                    df = add_rolling_features_etf(df)
                    all_data.append(df)
        curr += timedelta(days=1)

    if not all_data:
        raise ValueError("[错误] 未加载到任何 snapshot 数据")

    raw_df = pd.concat(all_data, ignore_index=True)
    print(f">>> 加载完成，总行数: {len(raw_df)}")

    best_std = float("inf")
    best_cfg = None
    best_df = None

    for h in horizon_list:
        for t in threshold_list:
            try:
                temp_df = generate_label_etf(raw_df.copy(), horizon=h, threshold=t)
                dist = temp_df["target"].value_counts(normalize=True)
                std = np.std(dist.values)
                print(f"[组合] horizon={h}, threshold={t}, std={std:.4f}")
                if std < best_std:
                    best_std = std
                    best_cfg = (h, t)
                    best_df = temp_df
            except Exception as e:
                print(f"[跳过] h={h}, t={t}, 原因: {e}")

    if best_df is None:
        raise ValueError("[错误] 所有参数组合均失败，无法训练")

    print(f"[最终选择] horizon={best_cfg[0]}, threshold={best_cfg[1]}, std={best_std:.4f}")
    evaluate_label_distribution(best_df)

    log_path = os.path.join(OUTPUT_PATH, f"train_best_log_{date_str}.txt")
    model_path = os.path.join(OUTPUT_PATH, f"model_best_{date_str}.pkl")
    feat_path = os.path.join(OUTPUT_PATH, f"feature_cols_best_{date_str}.txt")

    train_model_etf(best_df, model_path, log_path, feat_path)