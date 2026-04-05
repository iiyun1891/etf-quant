# lbv3.py - 盈利为目标的标签生成函数（预测是否足以覆盖实盘交易成本）
import numpy as np
import pandas as pd
import sys
import os

# 添加项目根路径
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from config import HORIZON

def generate_label_etf(df, horizon=None, cost_threshold=0.0011, debug=False):
    """
    标签生成函数（盈利标签）:
    - target = 1：未来涨幅 ≥ 成本 → 可买入
    - target = 0：未来跌幅 ≥ 成本 → 可卖出
    - 其它震荡样本剔除

    参数:
        df (pd.DataFrame): 输入数据，需包含 mid 或 mid_price 列
        horizon (int): 向后预测步长（tick）（默认使用 config.HORIZON）
        cost_threshold (float): 手续费+佣金门槛（默认0.0011 ≈ 0.11%）
        debug (bool): 是否打印标签分布

    返回:
        pd.DataFrame: 含 target ∈ {0, 1} 的有效交易样本
    """
    horizon = horizon if horizon is not None else HORIZON

    df = df.copy()
    if "mid" not in df.columns:
        if "mid_price" in df.columns:
            df["mid"] = df["mid_price"]
        else:
            raise ValueError("数据中缺少 mid 或 mid_price 字段")

    df["future_mid"] = df["mid"].shift(-horizon)
    df["ret"] = (df["future_mid"] - df["mid"]) / df["mid"]
    df["target"] = -1

    df.loc[df["ret"] >= cost_threshold, "target"] = 1
    df.loc[df["ret"] <= -cost_threshold, "target"] = 0

    df.drop(columns=["future_mid"], inplace=True)
    df = df[df["target"] != -1].reset_index(drop=True)

    if debug:
        print("[lbv3] 标签分布:")
        print(df["target"].value_counts())
        print(df["target"].value_counts(normalize=True))

    return df