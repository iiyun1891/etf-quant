# === 计算时段内ETF波动率 ===
import pandas as pd
import os
import sys
from datetime import datetime, timedelta

# 添加上层目录用于导入 config.py
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from config import SH_Securities, SZ_Securities

# === 配置部分 ===
DATA_ROOT = "/data1/parsed_data/ETF"
OUTPUT_DIR = "./output"
os.makedirs(OUTPUT_DIR, exist_ok=True)
DEBUG_MODE = True  # 设置为 False 可关闭调试信息

# === 计算单个文件的日波动率 ===
def calculate_range_pct(file_path):
    try:
        df = pd.read_csv(file_path, low_memory=False)
        df["DataTimeStamp"] = pd.to_datetime(df["DataTimeStamp"], errors="coerce")
        df = df.dropna(subset=["DataTimeStamp"])
        df = df.sort_values("DataTimeStamp")

        if "BidPrice1" in df.columns and "AskPrice1" in df.columns:
            temp_mid = (df["BidPrice1"] + df["AskPrice1"]) / 2
            if temp_mid.notna().sum() > 0:
                df["mid_price"] = temp_mid
            elif "LastPrice" in df.columns:
                df["mid_price"] = df["LastPrice"]
            else:
                return None
        elif "LastPrice" in df.columns:
            df["mid_price"] = df["LastPrice"]
        else:
            return None

        df = df[df["mid_price"] > 0]
        if df.empty:
            return None

        # 调试输出：显示前几行行情快照数据
        if DEBUG_MODE:
            print(f"[DEBUG] 读取文件: {file_path}")
            preview_cols = [col for col in ["DataTimeStamp", "BidPrice1", "AskPrice1", "LastPrice", "mid_price"] if col in df.columns]
            print(df[preview_cols].head(5).to_string(index=False))

        range_pct = (df["mid_price"].max() - df["mid_price"].min()) / df["mid_price"].mean()
        symbol = os.path.basename(file_path).split("_")[0]
        symbol_clean = symbol.split(".")[0]
        if not (symbol_clean.encode() in SH_Securities or symbol_clean.encode() in SZ_Securities):
            if DEBUG_MODE:
                print(f"[SKIP] {symbol} 不在白名单，跳过")
            return None
        date = df["DataTimeStamp"].dt.date.iloc[0]
        return {"symbol": symbol_clean, "date": date, "range_pct": range_pct}
    except Exception:
        return None

# === 主逻辑 ===
def analyze_range_pct(start_date: str, end_date: str):
    start_dt = datetime.strptime(start_date, "%Y-%m-%d").date()
    end_dt = datetime.strptime(end_date, "%Y-%m-%d").date()
    current = start_dt

    all_records = []

    while current <= end_dt:
        folder = os.path.join(DATA_ROOT, f"{current.strftime('%Y%m%d')}_A")
        print(f"[RUN] 分析目录: {folder}")
        if not os.path.isdir(folder):
            current += timedelta(days=1)
            continue

        for file in os.listdir(folder):
            if not file.endswith(".csv"):
                continue
            rec = calculate_range_pct(os.path.join(folder, file))
            if rec:
                all_records.append(rec)

        current += timedelta(days=1)

    if not all_records:
        print("[DONE] 无可用数据。")
        return

    df = pd.DataFrame(all_records)
    df.to_csv(os.path.join(OUTPUT_DIR, f"daily_range_pct_{start_dt}_{end_dt}.csv"), index=False)

    # === 统计前20%入选频次 ===
    top_counter = {}
    total_days = {}

    for day, group in df.groupby("date"):
        group_sorted = group.sort_values("range_pct", ascending=False)
        top_k = int(len(group_sorted) * 0.2)
        top_20 = group_sorted.iloc[:top_k]["symbol"]

        for symbol in group["symbol"].unique():
            total_days[symbol] = total_days.get(symbol, 0) + 1
        for symbol in top_20:
            top_counter[symbol] = top_counter.get(symbol, 0) + 1

    summary = []
    for symbol in total_days:
        appear = total_days[symbol]
        top = top_counter.get(symbol, 0)
        summary.append({
            "symbol": symbol,
            "appear_days": appear,
            "top20_days": top,
            "top20_ratio": round(top / appear, 4)
        })

    rank_df = pd.DataFrame(summary).sort_values("top20_ratio", ascending=False)
    out_path = os.path.join(OUTPUT_DIR, f"stable_high_vol_etf_{start_dt}_{end_dt}.csv")
    rank_df.to_csv(out_path, index=False)
    print(f"[✓] 输出已保存: {out_path}")
    print(rank_df.head(10))

    # 额外输出：全时段 top20% ETF 列表
    top_n = int(len(rank_df) * 0.2)
    top_symbols = rank_df.iloc[:top_n]["symbol"].tolist()
    list_path = os.path.join(OUTPUT_DIR, f"top20_etf_list_{start_dt}_{end_dt}.txt")
    with open(list_path, "w") as f:
        f.write("[\n")
        for i, symbol in enumerate(top_symbols):
            comma = "," if i < len(top_symbols) - 1 else ""
            f.write(f'    b"{symbol}"{comma}\n')
        f.write("]\n")
    print(f"[✓] Top20% ETF 列表已保存: {list_path}")


if __name__ == "__main__":
    print("[INFO] 分析ETF日波动排名")
    start = input("起始日期（YYYY-MM-DD）：").strip()
    end = input("结束日期（YYYY-MM-DD）：").strip()
    analyze_range_pct(start, end)