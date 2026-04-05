# lbv3.py - 二分类标签（上涨=1， 下跌=0，剔除震荡）
import pandas as pd
import numpy as np
import sys
import os

DEBUG_MODE = False

def log(msg, level="INFO"):
    if level == "DEBUG" and not DEBUG_MODE:
        return
    print(f"[{level}] {msg}")

# 添加项目根路径
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from config import HORIZON, THRESHOLD
from config import TOP20_ETF_LIST

# 控制是否仅对 TOP20_ETF_LIST 内的标的生成标签
ONLY_LABEL_TOP20 = True

def generate_label_etf(df, horizon=None, debug=False, threshold=None):
    """
    标签生成函数（二分类版本）:
    - target = 1 表示上涨，0 表示下跌
    - 震荡区间（涨跌幅 <= threshold）样本被剔除

    参数:
        df (pd.DataFrame): 输入数据，需包含 mid 或 mid_price 列
        horizon (int): 预测步长（默认使用 config.HORIZON）
        threshold (float): 涨跌幅阈值（默认使用 config.THRESHOLD）
        debug (bool): 是否输出标签分布

    返回:
        pd.DataFrame: 含 target ∈ {0, 1} 的标签数据
    """
    horizon = horizon if horizon is not None else HORIZON
    threshold = threshold if threshold is not None else THRESHOLD
    log(f"正在生成二分类标签: ↑=1 ↓=0 | horizon={horizon}, threshold={threshold}", level="INFO")

    df = df.copy()
    if ONLY_LABEL_TOP20 and "SecurityID" in df.columns:
        symbol = str(df["SecurityID"].iloc[0])
        if len(symbol) == 6 and "ExchangeID" in df.columns:
            exch = df["ExchangeID"].iloc[0]
            if exch == "SH":
                symbol += ".SH"
            elif exch == "SZ":
                symbol += ".SZ"
        if symbol.split(".")[0].encode() not in TOP20_ETF_LIST:
            log(f"{symbol} 不在 TOP20_ETF_LIST 中，跳过标签生成", level="INFO")
            return pd.DataFrame()

    # 强制转换 DataTimeStamp 为 datetime 类型（毫秒级支持）
    if "DataTimeStamp" not in df.columns:
        raise ValueError("缺少 DataTimeStamp 列")
    df["DataTimeStamp"] = pd.to_datetime(df["DataTimeStamp"], errors="coerce", format="%Y-%m-%d %H:%M:%S.%f")
    df["SecondStamp"] = df["DataTimeStamp"].dt.floor("S")

    # 按毫秒时间戳排序，选择每秒钟内最早的一条
    df = df.sort_values("DataTimeStamp")
    # 在保留毫秒时间戳的基础上，只取每秒第一条用于训练
    df = df.groupby(["SecurityID", "SecondStamp"], as_index=False).first()

    # === 构造 mid 字段 ===
    if "mid" not in df.columns:
        if "mid_price" in df.columns:
            df["mid"] = df["mid_price"]
        elif "BidPrice1" in df.columns or "AskPrice1" in df.columns:
            df_bid = df.dropna(subset=["BidPrice1"]).sort_values("DataTimeStamp").groupby(["SecurityID", "SecondStamp"], group_keys=False).first()[["BidPrice1"]]
            df_ask = df.dropna(subset=["AskPrice1"]).sort_values("DataTimeStamp").groupby(["SecurityID", "SecondStamp"], group_keys=False).first()[["AskPrice1"]]
            df_mid = pd.concat([df_bid, df_ask], axis=1).reset_index()
            df_mid["mid"] = df_mid[["BidPrice1", "AskPrice1"]].mean(axis=1)
            df = df_mid.dropna(subset=["mid"]).copy()
            if "DataTimeStamp" not in df.columns and "SecondStamp" in df.columns:
                df["DataTimeStamp"] = df["SecondStamp"]
        else:
            raise ValueError("数据中缺少 mid 或可用于构造 mid 的 Bid/Ask 字段")

    # === 基于 DataTimeStamp 生成 future_mid 并计算收益率 ===
    if "DataTimeStamp" not in df.columns:
        raise ValueError("数据中缺少 DataTimeStamp 字段")
    df["DataTimeStamp"] = pd.to_datetime(df["DataTimeStamp"], errors="coerce")
    df = df.dropna(subset=["DataTimeStamp"])
    if df.empty:
        raise ValueError("DataTimeStamp 全为空，可能数据格式出错，无法生成标签")
    if df["DataTimeStamp"].isna().any():
        log("存在非法时间戳行，已自动跳过", level="WARN")
    df = df.sort_values("DataTimeStamp").reset_index(drop=True)

    # 构造目标 future_time：当前时间 + horizon 秒
    df["future_time"] = df["SecondStamp"] + pd.Timedelta(seconds=horizon)

    # future_df：以 future_time 为索引，提前聚合好未来每秒钟的 mid 值（未来视角）
    future_df = df.groupby(["SecurityID", "SecondStamp"], as_index=False)["mid"].mean()
    future_df = future_df.rename(columns={"SecondStamp": "future_time", "mid": "future_mid"})

    # merge：用未来时间对齐
    df = df.merge(future_df, on=["SecurityID", "future_time"], how="left")
    if debug:
        total = len(df)
        unmatched = df["future_mid"].isna().sum()
        log(f"无法匹配 future_mid 的样本数: {unmatched} / {total} ({unmatched / total:.2%})", level="DEBUG")
    df["ret"] = (df["future_mid"] - df["mid"]) / df["mid"]

    # === 调试输出 ===
    if debug:
        log("mid 值统计:", level="DEBUG")
        log(str(df["mid"].describe()), level="DEBUG")
        log("future_mid 值统计:", level="DEBUG")
        log(str(df["future_mid"].describe()), level="DEBUG")
        log("ret 分布:", level="DEBUG")
        log(str(df["ret"].describe()), level="DEBUG")
        log("有效样本数（非 NaN ret）:" + str(df["ret"].notna().sum()), level="DEBUG")

    # === 生成标签: 1=上涨, 0=下跌, NaN=震荡 ===
    df["target"] = np.select(
        [df["ret"] > threshold, df["ret"] < -threshold],
        [1, 0],
        default=np.nan
    )
    df.drop(columns=["future_time", "future_mid"], inplace=True)

    # === 清洗数据 ===
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["target"])
    df["target"] = df["target"].astype(int)

    # 添加 horizon 和 threshold 字段
    df["horizon"] = horizon
    df["threshold"] = threshold

    # === 标签分布打印 ===
    if debug:
        log("标签分布（二分类 0/1）", level="DEBUG")
        log(str(df["target"].value_counts()), level="DEBUG")
        log(str(df["target"].value_counts(normalize=True)), level="DEBUG")

    if "DataTimeStamp" not in df.columns and "SecondStamp" in df.columns:
        df["DataTimeStamp"] = df["SecondStamp"]

    return df

# 添加字段过滤逻辑，避免泄露字段写入
def save_feature_columns(df, tag):
    drop_cols = {"ret", "future_mid", "future_time", "target", "future_ret", "label", "label_ret", "horizon", "threshold"}
    feature_cols = [col for col in df.columns if col not in drop_cols]
    with open(f"feature_cols_{tag}.txt", "w") as f:
        for col in feature_cols:
            f.write(col + "\n")