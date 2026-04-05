import os
import sys
import pandas as pd

from config import (
    PARSED_DATA_SHARE_PATH,
    MODEL_PATH_SHARE,
    FEATURE_COL_PATH_SHARE
)

from data_loader.loader_share import load_data_share
from deprecated.preprocess_old import preprocess_data
from feature_engineering.base_features_share import add_base_features_share
from feature_engineering.rolling_features_share import add_rolling_features_share
from label_generator import generate_label_share
from model.train_share import train_model_share
from model.predict_share import predict_signal_share
from deprecated.evaluate_share import evaluate_share


def load_all_snapshot(folder_path):
    """兼容子目录或扁平结构的 snapshot 批量加载器"""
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
    # === 传入日期参数 ===
    try:
        date_folder = sys.argv[1]
    except IndexError:
        print("[用法] python main_local_test_share.py 20250430_A")
        sys.exit(1)

    folder_path = os.path.join(PARSED_DATA_SHARE_PATH, date_folder)
    print(f"\n>>> [SHARE] 开始处理测试日期: {date_folder}")

    # === 加载 snapshot 数据 ===
    snapshot = load_all_snapshot(folder_path)
    if snapshot.empty:
        sys.exit(0)

    # === 特征工程 + 标签 ===
    df = load_data_share(snapshot)
    df = preprocess_data(df)
    df = add_base_features_share(df)
    df = add_rolling_features_share(df)
    df = generate_label_share(df)

    if df.empty:
        print(f"[跳过] {date_folder} 无有效训练数据")
        sys.exit(0)

    # === 模型训练 ===
    train_model_share(df)

    # === 读取特征列文件（保证与训练一致） ===
    with open(FEATURE_COL_PATH_SHARE, "r") as f:
        features = [line.strip().split(":")[-1].strip() for line in f if line.strip()]

    # === 推理 + 评估 ===
    df = predict_signal_share(df, MODEL_PATH_SHARE, features)
    evaluate_share(df)

    print(f"\n>>> [SHARE] 股票测试完成: {date_folder} ✓")