import numpy as np
import pandas as pd
import sys
import os

# 添加项目根路径
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from config import HORIZON, THRESHOLD

def generate_label_etf(df, horizon=None, threshold=None, debug=False):
    """
    标签生成函数（自动使用 config 中的 HORIZON 和 THRESHOLD）：
    - 未来 horizon 步内最大涨幅 > threshold → 上涨（1）
    - 未来 horizon 步内最大跌幅 < -threshold → 下跌（-1）
    - 其余 → 横盘（0）
    """
    horizon = horizon if horizon is not None else HORIZON
    threshold = threshold if threshold is not None else THRESHOLD
    print(f"[INFO] 正在生成标签：horizon={horizon}, threshold={threshold}")

    df = df.copy()

    if "mid" not in df.columns:
        if "mid_price" in df.columns:
            df["mid"] = df["mid_price"]
        else:
            raise ValueError("数据中缺少 mid 或 mid_price 字段")

    mid = df["mid"]

    # 从当前时刻起向未来 horizon 步计算 max/min
    future_max = mid.shift(-1).rolling(window=horizon, min_periods=1).max()
    future_min = mid.shift(-1).rolling(window=horizon, min_periods=1).min()

    max_return = (future_max - mid) / mid
    min_return = (future_min - mid) / mid

    # 标签逻辑
    conditions = [
        max_return > threshold,
        min_return < -threshold
    ]
    choices = [1, -1]

    df["target"] = np.select(conditions, choices, default=0)

    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["target"])

    if debug:
        print("[标签分布]")
        print(df["target"].value_counts())
        print(df["target"].value_counts(normalize=True))
    return df