import numpy as np
import pandas as pd

def add_rolling_features_share(df: pd.DataFrame, windows=(5, 10, 20)) -> pd.DataFrame:
    """
    股票 share 的基础 rolling 特征（可控窗口）
    """
    df = df.copy()

    required_cols = ["mid_price", "mid_return", "price_return"]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"[缺少字段] rolling_features_share 依赖字段缺失: {col}")

    for window in windows:
        for col in required_cols:
            df[f"{col}_mean_{window}"] = df[col].rolling(window).mean()
            df[f"{col}_std_{window}"] = df[col].rolling(window).std()
            df[f"{col}_max_{window}"] = df[col].rolling(window).max()
            df[f"{col}_min_{window}"] = df[col].rolling(window).min()

    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    # 不自动填充 NaN，交给主流程统一处理
    return df


def add_rolling_features_hf_share(df: pd.DataFrame, window=5, minimal=False) -> pd.DataFrame:
    """
    股票 share 高频 rolling 特征（默认窗口5秒）
    可通过 minimal 控制是否只生成核心字段
    """
    df = df.copy()

    required_cols = ['BidPx1', 'AskPx1', 'mid_price', 'mid_return', 'LastPrice', 'BidVolume1', 'HighestPrice', 'LowestPrice']
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"[缺少字段] rolling_features_hf_share 依赖字段缺失: {col}")

    # spread 衍生字段（若前面未生成）
    if 'spread' not in df.columns:
        df["spread"] = df["AskPx1"] - df["BidPx1"]

    # 核心高频 rolling 特征
    df["hf_mid_return_5s"] = df["mid_return"].rolling(window).mean()
    df["hf_spread_mean_5s"] = df["spread"].rolling(window).mean()
    df["hf_spread_std_5s"] = df["spread"].rolling(window).std()
    df["hf_volatility_5s"] = df["mid_price"].rolling(window).std()

    if not minimal:
        df["hf_skewness_5s"] = df["mid_return"].rolling(window).skew()
        df["hf_kurtosis_5s"] = df["mid_return"].rolling(window).kurt()
        df["hf_volume_avg_5s"] = df["BidVolume1"].rolling(window).mean()
        df["hf_turnover_corr_5s"] = df["BidVolume1"].rolling(window).corr(df["mid_price"])
        df["hf_high2low_5s"] = df["HighestPrice"].rolling(window).max() - df["LowestPrice"].rolling(window).min()
        df["hf_return_max_5s"] = df["mid_return"].rolling(window).max()
        df["hf_return_min_5s"] = df["mid_return"].rolling(window).min()
        df["hf_return_std_5s"] = df["mid_return"].rolling(window).std()
        df["hf_return_skew_5s"] = df["mid_return"].rolling(window).skew()
        df["hf_return_kurt_5s"] = df["mid_return"].rolling(window).kurt()
        df["hf_price_spread_5s"] = df["spread"].rolling(window).mean()
        df["hf_price_range_5s"] = df["LastPrice"].rolling(window).max() - df["LastPrice"].rolling(window).min()
        df["hf_volume_std_5s"] = df["BidVolume1"].rolling(window).std()
        df["hf_volume_cv_5s"] = df["hf_volume_std_5s"] / (df["hf_volume_avg_5s"] + 1e-9)
        df["hf_high2low_vol_corr_5s"] = (df["HighestPrice"] - df["LowestPrice"]).rolling(window).corr(df["BidVolume1"])

    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    return df