import numpy as np
import pandas as pd
import sys
import os

# 添加项目根路径
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from config import HORIZON, THRESHOLD

def generate_label_etf(df, horizon=None, debug=False, threshold=None):
    """
    标签生成函数（方向判断版本）：
    - target = sign(mid_price[t + horizon] - mid_price[t])
      → 1 表示上涨，-1 表示下跌，0 表示横盘

    参数:
        df (pd.DataFrame): 必须包含 mid 或 mid_price 列
        horizon (int): 预测步长，默认使用 config.HORIZON
        debug (bool): 是否输出标签分布

    返回:
        pd.DataFrame: 添加 target 标签列
    """
    horizon = horizon if horizon is not None else HORIZON
    threshold = threshold if threshold is not None else THRESHOLD
    print(f"[INFO] 正在生成方向标签：horizon={horizon}, threshold={threshold}")

    df = df.copy()

    # 检查或生成 mid 字段
    if "mid" not in df.columns:
        if "mid_price" in df.columns:
            df["mid"] = df["mid_price"]
        else:
            raise ValueError("数据中缺少 mid 或 mid_price 字段，无法生成标签")

    # 计算标签：未来 horizon 步价格 - 当前价格，基于 threshold 判定
    df["future_mid"] = df["mid"].shift(-horizon)
    diff = df["future_mid"] - df["mid"]
    df["target"] = np.select(
        [diff > threshold, diff < -threshold],
        [1, -1],
        default=0
    )
    df.drop(columns=["future_mid"], inplace=True)

    # 清洗无效值
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["target"])

    # 可选调试输出
    if debug:
        print("[标签分布]")
        print(df["target"].value_counts())
        print(df["target"].value_counts(normalize=True))

    return df