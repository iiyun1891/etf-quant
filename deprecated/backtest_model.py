import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import os
import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import classification_report, accuracy_score
from config import FUTURE_SECONDS, TICK_THRESHOLD, OUTPUT_PATH

def backtest_model(
    snapshot_csv_path,
    model_path,
    feature_cols=None,
    preprocess_fn=None,
    base_feature_fn=None,
    rolling_feature_fn=None,
    label_fn=None,
    horizon=FUTURE_SECONDS,
    threshold=TICK_THRESHOLD,
    output_dir=os.path.join(OUTPUT_PATH, "backtest"),
    return_stat=False
):
    """
    回测主函数：
    - 自动读取 snapshot 数据，做特征工程、标签生成、模型预测。
    - 如果 return_stat=True，则返回一行统计列表（用于汇总）。
    - 否则生成日志文本文件。
    """

    # ===== 加载特征列 =====
    if feature_cols is None:
        feature_path = os.path.join(os.path.dirname(model_path), "feature_cols.txt")
        if not os.path.exists(feature_path):
            raise FileNotFoundError(f"[错误] 未提供 feature_cols，也未找到默认路径: {feature_path}")
        with open(feature_path, "r") as f:
            feature_cols = [line.strip().split(":")[-1].strip() for line in f if line.strip()]
        print(f">>> 自动加载特征列，共 {len(feature_cols)} 个")

    if output_dir and not return_stat:
        os.makedirs(output_dir, exist_ok=True)

    # ===== 加载数据并生成特征 + 标签 =====
    df = pd.read_csv(snapshot_csv_path)
    df = preprocess_fn(df)
    df = base_feature_fn(df)
    df = rolling_feature_fn(df)
    df = label_fn(df, horizon=horizon, threshold=threshold, debug=False)

    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=feature_cols + ["target"])
    df = df.sort_values("DataTimeStamp").reset_index(drop=True)

    if df.empty:
        raise ValueError("[错误] 回测数据为空，终止执行")

    # ===== 模型预测 =====
    model = joblib.load(model_path)
    pred_class = model.predict(df[feature_cols])

    # ===== 标签映射（支持三分类） =====
    if set(pred_class).issubset({0, 1, 2}):
        pred_label = pd.Series(pred_class).map({0: -1, 1: 0, 2: 1})
    else:
        pred_label = pd.Series(pred_class)

    true_label = df["target"]
    total = len(df)
    acc = accuracy_score(true_label, pred_label)

    # ===== 每类标签准确率统计 =====
    stat = {"total": total, "acc": acc}
    for label in [-1, 0, 1]:
        mask = true_label == label
        stat[f"count_{label}"] = int(mask.sum())
        stat[f"acc_{label}"] = (pred_label[mask] == true_label[mask]).mean() if mask.sum() > 0 else 0.0

    # ===== 如果用于汇总统计 =====
    if return_stat:
        return [
            total, acc,
            stat["count_-1"], stat["acc_-1"],
            stat["count_0"], stat["acc_0"],
            stat["count_1"], stat["acc_1"]
        ]

    # ===== 默认模式下：输出日志文件 =====
    security_id = df["SecurityID"].iloc[0] if "SecurityID" in df.columns else "unknown"
    report = classification_report(true_label, pred_label, labels=[-1, 0, 1], zero_division=0)
    log_path = os.path.join(output_dir, f"backtest_log_{security_id}.txt")

    with open(log_path, "w") as f:
        f.write(f"snapshot_csv_path: {snapshot_csv_path}\n")
        f.write(f"model_path: {model_path}\n")
        f.write(f"horizon: {horizon}, threshold: {threshold}\n")
        f.write(f"total samples: {total}\n")
        f.write(f"accuracy: {acc:.4f}\n\n")
        f.write(">>> 分类报告:\n")
        f.write(report)

    print(f"[完成] {security_id} 回测结果已保存: {log_path}")