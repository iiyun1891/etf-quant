import numpy as np
import pandas as pd

def add_base_features_etf(df):
    """
    给ETF的snapshot数据添加基础特征，包含字段兼容、异常处理、字段补全：
    - mid_price / volume_imbalance / mid_return / price_return / mid
    - best_bid_qty / best_ask_qty / bid_ask_imbalance
    - spread_change / spread_change_rate / mid_acceleration
    - price_volatility / local_max_min_diff
    （已移除 spread / AskPx1 / AskPrice1 相关字段）
    """
    df = df.copy()

    # ===== 字段兼容处理 =====
    if 'BidPx1' not in df.columns and 'BidPrice1' in df.columns:
        df['BidPx1'] = df['BidPrice1']

    # ===== 字段存在性检查 =====
    required_cols = ['BidPx1', 'BidVolume1', 'AskVolume1', 'LastPrice']
    missing_cols = [col for col in required_cols if col not in df.columns]
    for col in missing_cols:
        df[col] = 0  # 自动填补缺失字段，避免报错

    # ===== mid_price 优先使用 LastPrice，其次 BidPx1 =====
    # 构造 mid_price 候选字段
    df['mid_price_raw'] = np.where(
        df['LastPrice'] > 0,
        df['LastPrice'],
        df['BidPx1']
    )

    # 确保有时间戳并取整秒
    df['SecondStamp'] = pd.to_datetime(df['DataTimeStamp']).dt.floor('S')

    # 按秒聚合 mid_price 为均值
    df['mid_price'] = df.groupby(['SecurityID', 'SecondStamp'])['mid_price_raw'].transform('mean')

    # ===== 基础特征（去除 spread）=====
    df['volume_imbalance'] = (df['BidVolume1'] - df['AskVolume1']) / (df['BidVolume1'] + df['AskVolume1'] + 1e-6)
    df['mid_return'] = np.log(df['mid_price'] / df['mid_price'].shift(1) + 1e-6)
    df['price_return'] = df['mid_price'].pct_change()
    df['mid'] = df['mid_price']  # 用于标签生成

    # ===== 高阶特征 =====
    df['best_bid_qty'] = df['BidVolume1']
    df['best_ask_qty'] = df['AskVolume1']
    # ===== 下跌捕捉结构性特征 =====
    df["is_last_below_bid1"] = (df["LastPrice"] < df["BidPx1"]).astype(int)
    df["lastprice_diff_ratio"] = (df["LastPrice"] - df["BidPx1"]) / (df["BidPx1"].replace(0, np.nan))
    df["mid_last_spread"] = df["mid_price"] - df["LastPrice"]
    df["bid_pressure_ratio"] = df["BidVolume1"] / (df["BidVolume1"] + df["AskVolume1"] + 1e-6)
    df['bid_ask_imbalance'] = (df['best_bid_qty'] - df['best_ask_qty']) / (df['best_bid_qty'] + df['best_ask_qty'] + 1e-6)
    df['mid_acceleration'] = df['mid_return'].diff()

    # ===== 增强特征 =====
    df['price_volatility'] = df['mid_price'].rolling(window=10, min_periods=1).std()
    df['local_max'] = df['mid_price'].rolling(window=5, min_periods=1).max()
    df['local_min'] = df['mid_price'].rolling(window=5, min_periods=1).min()
    df['local_max_min_diff'] = df['local_max'] - df['local_min']

    # ===== 数据清洗 =====
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.fillna(0, inplace=True)

    return df