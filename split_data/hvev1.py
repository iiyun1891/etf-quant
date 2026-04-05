def split_etf_by_volatility(etf_data_dict, quantile=0.75):
    """
    根据每只 ETF 的历史波动率（使用标准差）将其分为高波动与低波动组。
    参数:
        etf_data_dict (dict): {etf_code: pd.DataFrame, ...}
        quantile (float): 分位数阈值（默认上四分位作为高波动）
    返回:
        tuple: (high_vol_etfs, low_vol_etfs)
    """
    import pandas as pd

    vol_map = {}
    for etf, df in etf_data_dict.items():
        if "mid" in df.columns:
            vol = df["mid"].std()
            vol_map[etf] = vol

    vol_series = pd.Series(vol_map)
    threshold = vol_series.quantile(quantile)
    high_vol = vol_series[vol_series >= threshold]
    low_vol = vol_series[vol_series < threshold]

    # 输出到 txt 文件
    with open("volatility_split_summary.txt", "w", encoding="utf-8") as f:
        f.write("=== 高波动 ETF ===\n")
        for etf, vol in high_vol.items():
            f.write(f"{etf}: {vol:.6f}\n")
        f.write("\n=== 低波动 ETF ===\n")
        for etf, vol in low_vol.items():
            f.write(f"{etf}: {vol:.6f}\n")

    return high_vol.index.tolist(), low_vol.index.tolist()


def tag_high_volatility_minutes(df, window=5, threshold=None):
    """
    标记每一分钟是否属于“高波动”区间（基于 rolling std）。
    参数:
        df (pd.DataFrame): 包含时间索引和 mid 列的行情数据
        window (int): rolling 窗口大小（分钟）
        threshold (float): 可选自定义阈值；若为 None，则用上分位数自动划分
    返回:
        pd.DataFrame: 新增列 is_high_volatility ∈ {0, 1}
    """
    df = df.copy()
    df["rolling_std"] = df["mid"].rolling(window=window, min_periods=1).std()
    if threshold is None:
        threshold = df["rolling_std"].quantile(0.75)
    df["is_high_volatility"] = (df["rolling_std"] >= threshold).astype(int)
    return df


# ================= 新增：读取 parsed_data 并应用 split_etf_by_volatility =================
import os
import pandas as pd

def load_parsed_data(dates, base_dir="parsed_data"):
    """
    加载指定日期列表中的所有 ETF 数据
    参数:
        dates (list[str]): 日期列表，如 ["20240520", "20240521"]
        base_dir (str): 数据目录路径
    返回:
        dict: {etf_code: pd.DataFrame}
    """
    etf_data = {}
    for date in dates:
        date_dir = os.path.join(base_dir, date)
        if not os.path.exists(date_dir):
            print(f"[跳过] 未找到目录: {date_dir}")
            continue
        for file in os.listdir(date_dir):
            if file.endswith(".csv"):
                code = file.replace(".csv", "")
                path = os.path.join(date_dir, file)
                df = pd.read_csv(path)
                if code not in etf_data:
                    etf_data[code] = df
                else:
                    etf_data[code] = pd.concat([etf_data[code], df], ignore_index=True)
    return etf_data


from datetime import datetime, timedelta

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

    # 构造日期列表
    dates = []
    current = start_date
    while current <= end_date:
        dates.append(current.strftime("%Y%m%d"))
        current += timedelta(days=1)

    print(f"[INFO] 将分析 {len(dates)} 个交易日：{dates}")
    data = load_parsed_data(dates)
    split_etf_by_volatility(data, quantile=0.75)

if __name__ == "__main__":
    main()
