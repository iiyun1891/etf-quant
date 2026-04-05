import os
import sys
import pandas as pd

from config import (
    PARSED_DATA_ETF_PATH,
    MODEL_PATH_ETF,
    FEATURE_COL_PATH_ETF
)

from data_loader.loader_etf import load_data_etf
from deprecated.preprocess_old import preprocess_data
from feature_engineering.base_features_etf import add_base_features_etf
from feature_engineering.rolling_features_etf import add_rolling_features_etf
from label_generator import generate_label_etf
from deprecated.train_etf import train_model_etf
from model.predict_etf import predict_signal_etf
from deprecated.evaluate_etf import evaluate_etf


def load_all_snapshot(folder_path):
    """兼容子目录或扁平结构的 snapshot 加载器"""
    all_snapshot = []

    if not os.path.exists(folder_path):
        print(f"[警告] 目录不存在: {folder_path}，跳过")
        return pd.DataFrame()

    sub_items = os.listdir(folder_path)
    is_flat_file_mode = any(filename.endswith('_snapshot.csv') for filename in sub_items)

    if is_flat_file_mode:
        for filename in sub_items:
            if filename.endswith('_snapshot.csv'):
                df = pd.read_csv(os.path.join(folder_path, filename))
                if not df.empty:
                    all_snapshot.append(df)
    else:
        for sub_dir in sub_items:
            sub_path = os.path.join(folder_path, sub_dir)
            if os.path.isdir(sub_path):
                snapshot_file = os.path.join(sub_path, 'snapshot.csv')
                if os.path.exists(snapshot_file):
                    df = pd.read_csv(snapshot_file)
                    if not df.empty:
                        all_snapshot.append(df)

    if not all_snapshot:
        print(f"[警告] {folder_path} 中无有效 snapshot 数据")
        return pd.DataFrame()

    return pd.concat(all_snapshot, ignore_index=True)


if __name__ == '__main__':
    try:
        date_folder = sys.argv[1]
    except IndexError:
        print("[用法] python main_local_test_etf.py 20250430_A")
        sys.exit(1)

    folder_path = os.path.join(PARSED_DATA_ETF_PATH, date_folder)
    print(f"\n>>> [ETF] 开始处理测试日期: {date_folder}")

    snapshot = load_all_snapshot(folder_path)
    if snapshot.empty:
        sys.exit(0)

    # === 特征工程 + 标签 ===
    df = load_data_etf(snapshot)
    df = preprocess_data(df)
    df = add_base_features_etf(df)
    df = add_rolling_features_etf(df)
    df = generate_label_etf(df)

    if df.empty:
        print(f"[跳过] {date_folder} 无有效训练数据")
        sys.exit(0)

    # === 训练模型（默认保存至 config 路径）===
    train_model_etf(df)

    # === 加载特征列（推理用）===
    with open(FEATURE_COL_PATH_ETF, "r") as f:
        features = [line.strip().split(":")[-1].strip() for line in f if line.strip()]

    # === 推理 + 评估 ===
    df = predict_signal_etf(df, MODEL_PATH_ETF, features)
    evaluate_etf(df)

    print(f"\n>>> [ETF] 测试结束: {date_folder} ✓")