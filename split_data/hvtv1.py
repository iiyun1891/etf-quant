#high_volatility_time_split

import os
import pandas as pd
from datetime import datetime, timedelta

def tag_high_volatility_minutes(df, window=5, threshold=None):
    df = df.copy()
    df["datetime"] = pd.to_datetime(df["DataTimeStamp"])
    df.set_index("datetime", inplace=True)
    df = df.resample("1min").last()
    df["rolling_std"] = df["mid"].rolling(window=window, min_periods=1).std()
    if threshold is None:
        threshold = df["rolling_std"].quantile(0.75)
    df["is_high_volatility"] = (df["rolling_std"] >= threshold).astype(int)
    return df.reset_index()

def load_etf_minute_data(date_str, base_dir="parsed_data"):
    """
    加载指定日期下所有 ETF 的 mid 数据并合并为分钟线
    """
    path = os.path.join(base_dir, date_str)
    if not os.path.exists(path):
        print(f"[跳过] 未找到目录: {path}")
        return pd.DataFrame()

    dfs = []
    for file in os.listdir(path):
        if file.endswith(".csv"):
            df = pd.read_csv(os.path.join(path, file))
            if "mid" in df.columns and "DataTimeStamp" in df.columns:
                dfs.append(df[["DataTimeStamp", "mid"]])
    if not dfs:
        return pd.DataFrame()

    merged = pd.concat(dfs, ignore_index=True)
    return merged

def compute_session_volatility(df, date_str):
    """
    根据实际分钟数据将交易时段划分为等长的三个时间段，并计算每段的市场波动性（std）。
    """
    df = df.copy()
    df["datetime"] = pd.to_datetime(df["DataTimeStamp"])
    df.set_index("datetime", inplace=True)
    df.sort_index(inplace=True)

    # 限定交易时段 09:30–11:30 和 13:00–15:00
    morning_start = pd.to_datetime(f"{date_str} 09:30:00")
    morning_end = pd.to_datetime(f"{date_str} 11:30:00")
    afternoon_start = pd.to_datetime(f"{date_str} 13:00:00")
    afternoon_end = pd.to_datetime(f"{date_str} 15:00:00")

    mask = ((df.index >= morning_start) & (df.index < morning_end)) | ((df.index >= afternoon_start) & (df.index < afternoon_end))
    df = df.loc[mask]

    # 生成等间隔3段
    unique_minutes = df.index.floor("min").unique().sort_values()
    total = len(unique_minutes)
    if total < 3:
        print("[WARN] 可用分钟数不足，跳过分段")
        return

    split_points = [0, total // 3, 2 * total // 3, total]
    vol_results = {}
    for i in range(3):
        start = unique_minutes[split_points[i]]
        end = unique_minutes[split_points[i + 1] - 1] + pd.Timedelta(minutes=1)
        label = f"{start.time()}–{(end - pd.Timedelta(seconds=1)).time()}"
        sub_df = df[(df.index >= start) & (df.index < end)]
        vol = sub_df["mid"].std() if not sub_df.empty else float("nan")
        vol_results[label] = vol

    with open("session_volatility_summary.txt", "w", encoding="utf-8") as f:
        f.write(f"=== ETF 波动率动态划分（{date_str}）===\n")
        for label, vol in vol_results.items():
            f.write(f"{label:<23} 波动率: {vol:.6f}\n")
        max_label = max(vol_results, key=lambda k: vol_results[k] if pd.notnull(vol_results[k]) else -1)
        f.write(f"\n波动性最大时段: {max_label}\n")

def main():
    os.environ["IS_SERVER"] = "1"
    print("[DATE] 请输入日期范围用于分析 ETF 波动率")
    start_str = input("起始日期（YYYY-MM-DD）：").strip()
    end_str = input("结束日期（YYYY-MM-DD，可留空=单日）：").strip() or start_str

    try:
        start_date = datetime.strptime(start_str, "%Y-%m-%d")
        end_date = datetime.strptime(end_str, "%Y-%m-%d")
    except Exception:
        print("[ERR] 日期格式错误，请使用 YYYY-MM-DD")
        return

    current = start_date
    while current <= end_date:
        date_str = current.strftime("%Y%m%d")
        print(f"[INFO] 正在处理 {date_str}...")
        df = load_etf_minute_data(date_str)
        if df.empty:
            print(f"[跳过] {date_str} 无有效数据")
            current += timedelta(days=1)
            continue

        tagged = tag_high_volatility_minutes(df, window=5)
        save_path = f"vol_tag_{date_str}.csv"
        tagged.to_csv(save_path, index=False)
        print(f"[✓] 输出已保存至 {save_path}")

        compute_session_volatility(df, current.strftime("%Y-%m-%d"))

        current += timedelta(days=1)

if __name__ == "__main__":
    main()