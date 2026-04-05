
import numpy as np
import pandas as pd

# === Debug mode and logging ===
DEBUG_MODE = False

def log(msg, level="INFO"):
    if level == "DEBUG" and not DEBUG_MODE:
        return
    print(f"[{level}] {msg}")

def add_rolling_features_etf(df: pd.DataFrame, windows=(5, 10, 20)) -> pd.DataFrame:
    df = df.copy()

    # === 时间排序 & 秒级聚合 ===
    if "DataTimeStamp" in df.columns:
        df = df.sort_values("DataTimeStamp").reset_index(drop=True)
        df["SecondStamp"] = df["DataTimeStamp"].dt.floor("S")

        if "SecurityID" in df.columns:
            num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            df = df.groupby(["SecurityID", "SecondStamp"], as_index=False)[num_cols].mean()
        else:
            print("[警告] 缺少 SecurityID，groupby 可能导致多标的行情混淆！")

    required_cols = ['mid_price', 'mid_return', 'price_return']
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"[错误] 缺少必要字段: {col}")

    df = df.sort_values(["SecurityID", "SecondStamp"])
    df = df.set_index(["SecurityID", "SecondStamp"])

    for window in windows:
        for col in required_cols:
            df[f"{col}_mean_{window}"] = df.groupby(level=0)[col].rolling(window, min_periods=1).mean().values
            df[f"{col}_std_{window}"] = df.groupby(level=0)[col].rolling(window, min_periods=1).std().values
            df[f"{col}_max_{window}"] = df.groupby(level=0)[col].rolling(window, min_periods=1).max().values
            df[f"{col}_min_{window}"] = df.groupby(level=0)[col].rolling(window, min_periods=1).min().values

        # ====== 下跌结构性滚动特征 ======
        neg_return = df.groupby(level=0)["mid_return"].apply(lambda x: (x < 0).astype(int))
        df[f"neg_return_ratio_{window}"] = neg_return.groupby(level=0).rolling(window, min_periods=1).mean().values

        rolling_max = df.groupby(level=0)["mid_price"].rolling(window, min_periods=1).max().values
        df[f"drawdown_from_max_{window}"] = (df["mid_price"].values - rolling_max) / (rolling_max + 1e-9)

    df['mid_acceleration'] = df.groupby(level=0)['mid_return'].diff()
    df['price_volatility'] = df.groupby(level=0)['mid_price'].rolling(window=20, min_periods=1).std().values
    df['local_max'] = df.groupby(level=0)['mid_price'].rolling(window=5, min_periods=1).max().values
    df['local_min'] = df.groupby(level=0)['mid_price'].rolling(window=5, min_periods=1).min().values
    df['local_max_min_diff'] = df['local_max'] - df['local_min']

    df = df.reset_index()

    # 检查 SecurityID 字段是否存在
    if 'SecurityID' not in df.columns:
        print("[严重错误] SecurityID 字段丢失！当前列为：", df.columns.tolist())
        raise ValueError("推理失败：特征工程输出缺少 SecurityID 字段")

    if df['price_return'].nunique() <= 1:
        print("[警告] price_return 分布过窄，可能 mid_price 未变化，rolling 特征失效！")

    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.fillna(0, inplace=True)

    log(f"mid_price 分布：\n{df['mid_price'].describe()}", level="DEBUG")

    return df


def add_rolling_features_hf_etf(df: pd.DataFrame, window=5) -> pd.DataFrame:
    df = df.copy()

    required_cols = ['SecurityID', 'DataTimeStamp', 'BidPx1', 'mid_price', 'mid_return', 'LastPrice', 'HighestPrice', 'LowestPrice', 'BidVolume1']
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"[错误] 缺少必要字段: {col}")

    df = df.sort_values(["SecurityID", "DataTimeStamp"]).reset_index(drop=True)
    df = df.set_index(["SecurityID", "DataTimeStamp"])

    df["hf_mid_return_mean"] = df.groupby(level=0)["mid_return"].rolling(window, min_periods=1).mean().values
    df["hf_mid_return_std"] = df.groupby(level=0)["mid_return"].rolling(window, min_periods=1).std().values
    df["hf_mid_return_skew"] = df.groupby(level=0)["mid_return"].rolling(window, min_periods=1).skew().values
    df["hf_mid_return_kurt"] = df.groupby(level=0)["mid_return"].rolling(window, min_periods=1).kurt().values

    df["hf_volatility"] = df.groupby(level=0)["mid_price"].rolling(window, min_periods=1).std().values

    df["hf_high2low_range"] = df.groupby(level=0)["HighestPrice"].rolling(window, min_periods=1).max().values - \
                               df.groupby(level=0)["LowestPrice"].rolling(window, min_periods=1).min().values
    df["hf_lastprice_range"] = df.groupby(level=0)["LastPrice"].rolling(window, min_periods=1).max().values - \
                                df.groupby(level=0)["LastPrice"].rolling(window, min_periods=1).min().values

    df["hf_volume_mean"] = df.groupby(level=0)["BidVolume1"].rolling(window, min_periods=1).mean().values
    df["hf_volume_std"] = df.groupby(level=0)["BidVolume1"].rolling(window, min_periods=1).std().values
    df["hf_volume_cv"] = df["hf_volume_std"] / (df["hf_volume_mean"] + 1e-9)

    df["hf_volume_price_corr"] = df.groupby(level=0)["BidVolume1"].rolling(window, min_periods=1).corr(df["mid_price"]).values

    # 修复 range-volume 相关性
    df["hf_range_volume_corr"] = df.groupby(level=0).apply(
        lambda g: (g["HighestPrice"] - g["LowestPrice"]).rolling(window, min_periods=1).corr(g["BidVolume1"])
    ).reset_index(level=0, drop=True)

    if df["mid_price"].nunique() <= 1:
        print("[警告] mid_price 取值过于单一，滚动特征可能无效！")

    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.fillna(0, inplace=True)
    df = df.reset_index()

    return df