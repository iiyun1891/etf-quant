import pandas as pd
import numpy as np
import os
from datetime import datetime

# === 配置 ===
code = "159607.SZ"
date_str = "20250512"  # 根据你跑过的回测目录，换成任意已存在日期
horizon = 120
threshold = 0.003

# === 路径 ===
folder = f"/data1/parsed_data/ETF/{date_str}_A"
file_path = os.path.join(folder, f"{code}_snapshot.csv")

# === 读取原始数据 ===
df = pd.read_csv(file_path)
print(f"读取原始文件: {file_path}, 行数: {len(df)}")

# === 转换时间戳 ===
df["DataTimeStamp"] = pd.to_datetime(df["DataTimeStamp"], errors="coerce")
df["SecondStamp"] = df["DataTimeStamp"].dt.floor("S")

# === 计算 mid_price ===
df["mid_price"] = 0.5 * (df["BidPrice1"] + df["AskPrice1"])
df = df.dropna(subset=["mid_price", "SecondStamp"])

# === 秒级聚合（与训练/回测一致） ===
df = df.groupby("SecondStamp", as_index=False)["mid_price"].mean()
df = df.sort_values("SecondStamp").reset_index(drop=True)

# === 构造 future/now return ===
df["now_mid_price"] = df["mid_price"]
df["future_mid_price"] = df["mid_price"].shift(-horizon)
df["future_return"] = df["future_mid_price"] / df["now_mid_price"] - 1

# === 打印结构 ===
print("\n[基础波动结构]")
print(df["mid_price"].describe())

print("\n[future_return 分布]")
print(df["future_return"].describe())

print("\n[样本数量统计]")
print(f"上涨样本: {(df['future_return'] >= threshold).sum()}")
print(f"下跌样本: {(df['future_return'] <= -threshold).sum()}")
print(f"震荡样本: {df['future_return'].between(-threshold, threshold).sum()}")

print("\n[未来涨幅最大/最小样本]")
print(df[["SecondStamp", "now_mid_price", "future_mid_price", "future_return"]]
      .sort_values("future_return", ascending=False).head(5))
print(df[["SecondStamp", "now_mid_price", "future_mid_price", "future_return"]]
      .sort_values("future_return", ascending=True).head(5))