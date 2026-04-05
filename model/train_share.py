# train_share.py

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import joblib
import numpy as np
import pandas as pd
from tqdm import tqdm
from datetime import datetime, timedelta
from imblearn.over_sampling import SMOTE
from sklearn.metrics import classification_report
from xgboost import XGBClassifier

from config import (
    OUTPUT_PATH, PARSED_DATA_SHARE_PATH,
    HORIZON, THRESHOLD
)
from deprecated.preprocess_old import preprocess_data
from feature_engineering.base_features_share import add_base_features_share
from feature_engineering.rolling_features_share import add_rolling_features_share
from label_generator import generate_label_share

def format_date_str(start_date, end_date):
    if start_date == end_date:
        return start_date.strftime('%Y%m%d')
    else:
        return f"{start_date.strftime('%Y%m%d')}_{end_date.strftime('%Y%m%d')}"

def train_model_share(df: pd.DataFrame, model_path: str, log_path: str, feature_path: str):
    to_class_id = lambda x: {-1: 0, 0: 1, 1: 2}[x]
    to_label = lambda x: {0: -1, 1: 0, 2: 1}[x]
    exclude_cols = ["SecurityID", "ExchangeID", "DataTimeStamp", "target"]
    feature_cols = [col for col in df.columns if col not in exclude_cols]

    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=feature_cols + ["target"])
    df = df.sort_values("DataTimeStamp").reset_index(drop=True)

    if df.empty:
        raise ValueError("[SHARE][TRAIN] 输入数据为空，终止训练！")

    # 保存特征列
    os.makedirs(os.path.dirname(feature_path), exist_ok=True)
    with open(feature_path, "w") as f:
        for i, feat in enumerate(feature_cols, 1):
            f.write(f"{i:02d}: {feat}\n")

    split_idx = int(len(df) * 0.7)
    X_train, y_train = df[feature_cols].iloc[:split_idx], df["target"].iloc[:split_idx]
    X_test, y_test = df[feature_cols].iloc[split_idx:], df["target"].iloc[split_idx:]

    print("[SHARE][TRAIN] 原始训练集标签分布:")
    print(y_train.value_counts())

    y_train_class = y_train.map(to_class_id)
    y_test_class = y_test.map(to_class_id)

    smote = SMOTE(random_state=42)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train_class)

    print("[SHARE][TRAIN] SMOTE 后标签分布:")
    print(pd.Series(y_train_res).value_counts())

    print("[SHARE][TRAIN] 开始训练 XGBoost 模型")
    model = XGBClassifier(
        objective='multi:softmax', num_class=3, n_estimators=200, max_depth=6,
        learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
        reg_alpha=0.1, reg_lambda=1.0, use_label_encoder=False,
        eval_metric='mlogloss', random_state=42, n_jobs=-1
    )
    with tqdm(total=model.get_params()['n_estimators'], desc="训练进度", ncols=80) as pbar:
        model.fit(X_train_res, y_train_res)
        pbar.update(model.get_params()['n_estimators'])

    y_train_pred = pd.Series(model.predict(X_train)).map(to_label)
    y_test_pred = pd.Series(model.predict(X_test)).map(to_label)

    with open(log_path, "w") as f:
        f.write(">>> [SHARE] 训练集评估:\n")
        f.write(classification_report(y_train, y_train_pred, labels=[-1, 0, 1], zero_division=0) + "\n")
        f.write(">>> [SHARE] 测试集评估:\n")
        f.write(classification_report(y_test, y_test_pred, labels=[-1, 0, 1], zero_division=0) + "\n")

    joblib.dump(model, model_path)
    print(f"[SHARE][TRAIN] 模型保存成功: {model_path}")
    return model_path

if __name__ == '__main__':
    print(">>> 请输入训练起始日期 (格式: yyyy-mm-dd)：")
    start_str = input("起始日期: ").strip()
    end_str = input("结束日期（可留空以指定单日）: ").strip() or start_str

    start_date = datetime.strptime(start_str, "%Y-%m-%d").date()
    end_date = datetime.strptime(end_str, "%Y-%m-%d").date()
    date_tag = format_date_str(start_date, end_date)

    # 自动构造日志路径
    model_path = os.path.join(OUTPUT_PATH, f"model_share_{date_tag}.pkl")
    log_path = os.path.join(OUTPUT_PATH, f"train_share_log_{date_tag}.txt")
    feature_path = os.path.join(OUTPUT_PATH, f"feature_cols_share_{date_tag}.txt")

    # 构造日期列表
    date_list = []
    curr = start_date
    while curr <= end_date:
        date_list.append(curr.strftime("%Y%m%d") + "_A")
        curr += timedelta(days=1)

    all_df = []
    for date in date_list:
        folder = os.path.join(PARSED_DATA_SHARE_PATH, date)
        if not os.path.isdir(folder):
            print(f"[跳过] 不存在目录: {folder}")
            continue
        for file in os.listdir(folder):
            if file.endswith("_snapshot.csv"):
                df = pd.read_csv(os.path.join(folder, file))
                if not df.empty:
                    all_df.append(df)

    if not all_df:
        raise ValueError("[SHARE][MAIN] 没有加载到任何 snapshot 数据")

    df = pd.concat(all_df, ignore_index=True)
    print(f">>> 共加载 snapshot 数据: {len(df)}")

    df = preprocess_data(df)
    df = add_base_features_share(df)
    df = add_rolling_features_share(df)
    df = generate_label_share(df, horizon=HORIZON, threshold=THRESHOLD, debug=True)

    train_model_share(df, model_path, log_path, feature_path)