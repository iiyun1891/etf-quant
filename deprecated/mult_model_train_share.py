import os
import joblib
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.metrics import classification_report
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from config import MODEL_TYPE, MODEL_PATH_SHARE, FEATURE_COL_PATH_SHARE

def train_model_share(df: pd.DataFrame, log_file_path: str):
    def to_class_id(label): return {-1: 0, 0: 1, 1: 2}[label]
    def to_label(class_id): return {0: -1, 1: 0, 2: 1}[class_id]

    exclude_cols = ["SecurityID", "ExchangeID", "DataTimeStamp", "target"]
    feature_cols = [col for col in df.columns if col not in exclude_cols]

    # 保存特征列
    os.makedirs(os.path.dirname(FEATURE_COL_PATH_SHARE), exist_ok=True)
    with open(FEATURE_COL_PATH_SHARE, "w") as f:
        for i, feat in enumerate(feature_cols, 1):
            f.write(f"{i:02d}: {feat}\n")
    print(f"[SHARE][TRAIN] 特征列保存成功: {FEATURE_COL_PATH_SHARE}")

    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=feature_cols + ["target"])
    df = df.sort_values("DataTimeStamp").reset_index(drop=True)
    if df.empty:
        raise ValueError("[SHARE][TRAIN] 输入数据为空，无法训练！")

    # 切分数据
    split_idx = int(len(df) * 0.7)
    X_train = df[feature_cols].iloc[:split_idx]
    y_train = df["target"].iloc[:split_idx]
    X_test = df[feature_cols].iloc[split_idx:]
    y_test = df["target"].iloc[split_idx:]
    y_train_class = y_train.map(to_class_id)
    y_test_class = y_test.map(to_class_id)

    print(">>> [SHARE] 原始训练集标签分布:")
    print(y_train.value_counts())
    with open(log_file_path, "a") as f:
        f.write(">>> [SHARE] 原始训练集标签分布:\n")
        f.write(str(y_train.value_counts()) + "\n\n")

    # 选择模型
    if MODEL_TYPE == 'xgboost':
        model = XGBClassifier(
            objective='multi:softmax',
            num_class=3,
            n_estimators=200,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            use_label_encoder=False,
            eval_metric="mlogloss",
            random_state=42,
            n_jobs=-1
        )
    elif MODEL_TYPE == 'lightgbm':
        model = LGBMClassifier(
            objective='multiclass',
            num_class=3,
            n_estimators=200,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=42,
            n_jobs=-1
        )
    elif MODEL_TYPE == 'catboost':
        model = CatBoostClassifier(
            iterations=200,
            depth=6,
            learning_rate=0.05,
            l2_leaf_reg=1.0,
            random_seed=42,
            loss_function='MultiClass',
            verbose=0
        )
    elif MODEL_TYPE == 'random_forest':
        model = RandomForestClassifier(
            n_estimators=200,
            max_depth=6,
            random_state=42,
            n_jobs=-1
        )
    else:
        raise ValueError(f"[SHARE][错误] 不支持的模型类型: {MODEL_TYPE}")

    print(f">>> [SHARE] 开始训练模型: {MODEL_TYPE}")
    n_rounds = model.get_params().get("n_estimators", 1)
    with tqdm(total=n_rounds, desc=f"{MODEL_TYPE} 训练进度", ncols=80) as pbar:
        model.fit(X_train, y_train_class)
        pbar.update(n_rounds)

    # 模型评估
    y_train_pred = pd.Series(model.predict(X_train)).map(to_label)
    y_test_pred = pd.Series(model.predict(X_test)).map(to_label)
    train_report = classification_report(y_train, y_train_pred, labels=[-1, 0, 1], zero_division=0)
    test_report = classification_report(y_test, y_test_pred, labels=[-1, 0, 1], zero_division=0)

    print(">>> [SHARE] 训练集评估结果：\n", train_report)
    print(">>> [SHARE] 测试集评估结果：\n", test_report)
    with open(log_file_path, "a") as f:
        f.write(f">>> [SHARE] 训练集评估结果（{MODEL_TYPE}）:\n" + train_report + "\n")
        f.write(f">>> [SHARE] 测试集评估结果（{MODEL_TYPE}）:\n" + test_report + "\n")

    # 保存模型
    os.makedirs(os.path.dirname(MODEL_PATH_SHARE), exist_ok=True)
    joblib.dump(model, MODEL_PATH_SHARE)
    print(f">>> [SHARE] 模型保存成功: {MODEL_PATH_SHARE}")
    with open(log_file_path, "a") as f:
        f.write(f">>> 模型保存完成: {MODEL_PATH_SHARE}\n")

    return MODEL_PATH_SHARE