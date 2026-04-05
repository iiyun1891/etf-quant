# tev3.py - 训练模型（兼容 hXtY 命名逻辑，无 best_ 前缀，支持自动/交互两种模式）

import os
import sys

# 添加项目根目录到模块路径（确保 feature_engineering 可导入）
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from xgboost import XGBClassifier
from sklearn.metrics import classification_report
import re

# 添加基础特征和滚动特征
from feature_engineering.base_features_etf import add_base_features_etf
from feature_engineering.rolling_features_etf import add_rolling_features_etf

DEBUG_MODE = True

def log(msg, level="INFO"):
    if level == "DEBUG" and not DEBUG_MODE:
        return
    print(f"[{level}] {msg}")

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
from config import TOP20_ETF_LIST

# 控制是否仅训练 TOP20_ETF_LIST 中的标的
ONLY_TRAIN_TOP20 = False

# ================== 工具函数 ==================

# 统一降采样到秒级，按 SecurityID 分组
def downsample_to_seconds(df):
    df = df.copy()
    df = df.sort_values("DataTimeStamp")
    df["SecondStamp"] = df["DataTimeStamp"].dt.floor("S")
    df = df.groupby(["SecurityID", "SecondStamp"]).agg("last").reset_index()
    return df

def load_feature_cols(path):
    with open(path, "r") as f:
        return [line.strip() for line in f if line.strip()]

def train_model(df, features, model_path, log_path):
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    df = df[df["target"].isin([0, 1])]

    unique_labels = df["target"].unique()
    if len(unique_labels) < 2:
        raise ValueError(f"[中止训练] 标签仅包含一个类别：{unique_labels}")

    drop_cols = ["ret", "future_mid", "future_time", "target", "future_ret", "label", "label_ret"]
    safe_features = [f for f in features if f not in drop_cols]
    X = df[safe_features]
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
    log(f"模型已保存: {model_path}", level="INFO")

    plt.figure(figsize=(10, 6))
    importance = model.feature_importances_
    feature_names = safe_features
    if len(importance) != len(feature_names):
        log("特征数量与重要性长度不符，跳过绘图", level="WARN")
        return
    sorted_idx = np.argsort(importance)[::-1]
    top_n = min(30, len(feature_names))
    plt.barh(range(top_n), importance[sorted_idx[:top_n]])
    plt.yticks(range(top_n), [feature_names[i] for i in sorted_idx[:top_n]])
    plt.xlabel("Importance")
    plt.title("Feature Importance (Top 30)")
    plt.tight_layout()
    plt.savefig(model_path.replace(".pkl", "_importance.png"))

# ================== 主程序入口 ==================
if __name__ == "__main__":
    files = os.listdir(OUTPUT_PATH)
    pattern = r"labeled_ret_(h\d+t\d+)\.csv"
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
        raise RuntimeError("[X] 未找到任何参数组合文件 (labeled_ret_hXtY.csv)，请先运行 lbv3")

    log("可用的参数组合：", level="INFO")
    for h0, t0, tag in available:
        t_clean = format(t0, '.10g')
        log(f"  - horizon={h0}, threshold={t_clean}, tag={tag}", level="DEBUG")

    tag_match = [tag for h0, t0, tag in available if h0 == h and abs(t0 - t) < 1e-8]
    if not tag_match:
        raise ValueError("[X] 输入组合未找到")
    tag = tag_match[0]

    labeled_path = os.path.join(OUTPUT_PATH, f"labeled_ret_{tag}.csv")
    feature_path = os.path.join(OUTPUT_PATH, f"feature_cols_{tag}.txt")
    model_path = os.path.join(OUTPUT_PATH, f"model_{tag}.pkl")
    log_path = os.path.join(OUTPUT_PATH, f"train_log_{tag}.txt")

    if not os.path.exists(labeled_path):
        raise FileNotFoundError(f"[X] 未找到标签数据: {labeled_path}，请先运行 lbv3")
    if not os.path.exists(feature_path):
        raise FileNotFoundError(f"[X] 未找到特征字段: {feature_path}")

    df = pd.read_csv(labeled_path, low_memory=False)
    if ONLY_TRAIN_TOP20:
        df = df[df["SecurityID"].apply(lambda x: x.encode() in TOP20_ETF_LIST)]
        if df.empty:
            raise ValueError("[X] 所有数据被 TOP20_ETF_LIST 筛除，无法训练")
    df["DataTimeStamp"] = pd.to_datetime(df["DataTimeStamp"], errors="coerce")
    df = df.dropna(subset=["DataTimeStamp"])
    # ==== 强制确保 SecurityID 存在 ====
    if "SecurityID" not in df.columns:
        raise ValueError("[X] 缺失 SecurityID 字段，请确保数据源包含此字段")
    df = df.sort_values("DataTimeStamp")

    # 添加基础特征和滚动特征构造
    # 统一聚合为“每秒取最后一条数据”，保持实盘与训练一致
    df = add_base_features_etf(df)
    df = add_rolling_features_etf(df)

    # === 补充：检查 mid_price 是否成功构造 ===
    if "mid_price_std_10" in df.columns and df["mid_price_std_10"].isnull().all():
        log("mid_price_std_10 全为 NaN，mid_price 可能未正确构造", level="WARN")

    drop_cols = [
        "target", "ret", "future_mid", "future_time", "future_ret",
        "label", "label_ret", "DataTimeStamp", "SecurityID", "SecondStamp",
        "SourceType", "drawdown_from_max_5", "drawdown_from_max_10", "drawdown_from_max_20"
    ]
    feature_cols = [col for col in df.columns if col not in drop_cols and pd.api.types.is_numeric_dtype(df[col])]

    # ========== 特征完整性严格检查 ==========
    if len(feature_cols) < 10:
        raise ValueError(f"[X] 特征数过少，仅有 {len(feature_cols)} 个，必须 >=10 个")

    required_features = ["price_return", "mid_price_std_10", "volume_imbalance"]
    missing = [f for f in required_features if f not in feature_cols]
    if missing:
        raise ValueError(f"[X] 缺少关键特征字段: {missing}")

    nan_features = [col for col in feature_cols if df[col].isnull().all()]
    if nan_features:
        raise ValueError(f"[X] 以下特征列全部为 NaN，可能特征工程失败: {nan_features}")

    log(f"特征数 = {len(feature_cols)}，核心字段完整", level="INFO")

    with open(feature_path, "w") as f:
        for col in feature_cols:
            f.write(f"{col}\n")

    train_model(df, feature_cols, model_path, log_path)