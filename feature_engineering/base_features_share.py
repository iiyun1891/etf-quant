import numpy as np
import pandas as pd

def add_base_features_share(df):
    """
    股票 snapshot 数据的基础特征提取函数。
    提取以下特征（与 ETF 项目保持一致）：
    - mid_price: 中间价（优先使用 LastPrice）
    - spread: 买一卖一价差
    - volume_imbalance: 买卖挂单差异度
    - mid_return: 对数收益率
    - price_return: 线性收益率
    - mid: 复制 mid_price，供标签生成器使用
    """
    df = df.copy()

    # ========= 字段存在性检查 =========
    required_cols = ['LastPrice', 'BidPx1', 'AskPx1', 'BidVolume1', 'AskVolume1']
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"[严重错误] 股票 snapshot 数据缺少字段: {missing_cols}")

    # ========= 特征计算 =========

    # mid_price: 主要用于后续标签与收益率
    df['mid_price'] = np.where(
        df['LastPrice'] > 0,
        df['LastPrice'],
        df['BidPx1']
    )

    # spread: 买一卖一价差
    df['spread'] = df['AskPx1'] - df['BidPx1']

    # volume_imbalance: 买卖一档量的相对差
    df['volume_imbalance'] = (
        df['BidVolume1'] - df['AskVolume1']
    ) / (df['BidVolume1'] + df['AskVolume1'] + 1e-6)

    # mid_return: 对数收益率
    df['mid_return'] = np.log(df['mid_price'] / df['mid_price'].shift(1))

    # price_return: 线性收益率
    df['price_return'] = df['mid_price'].pct_change()

    # mid: 供标签生成器使用（逻辑隔离，避免引用 mid_price 本身）
    df['mid'] = df['mid_price']

    # ========= 替换 inf → NaN，避免模型出错 =========
    df = df.replace([np.inf, -np.inf], np.nan)

    return df