# === 写入 acc_hXXtYYY.csv 文件用于 rtmv2 模型评估 ===
# 无论是否实盘交易，若存在预测统计数据即写入
#!/usr/bin/python
# -*- coding: UTF-8 -*-
# mr_ev1.py — 实盘预测 + 时间实时评估（适配二分类）

#
# 启动时询问是否启用实盘交易（True 表示交易，False 表示仅预测）
spi_trading = None  # 用于交易 SPI

import sys
# 控制台调试输出控制开关
DEBUG_MODE = False  # 设置为 True 启用 debug 输出

# ===== 统一日志函数 =====
def log(msg, level="INFO"):
    if level == "DEBUG" and not DEBUG_MODE:
        return
    print(f"[{level}] {msg}")
# ===== 实盘交易启用交互，程序启动时立即询问 =====
if "--no-trade" in sys.argv:
    ENABLE_TRADING = False
else:
    ENABLE_TRADING = input("是否启用实盘交易？输入 y 启用，其他键跳过: ").strip().lower() == 'y'

import os
import sys
import signal

# ========== 中断信号处理 ========== #
def handle_exit(signum, frame):
    print("[退出] 接收到中断信号，准备保存统计结果...")
    save_statistics_and_exit()

signal.signal(signal.SIGINT, handle_exit)
# 新增: 记录每日每只ETF信号数量及信号分布
signal_count = {}  # key = (date, symbol), value = {"total": int, 0: int, 1: int}
# ====== 信号命中统计与摘要输出 ======
def update_signal_count(signal, hit):
    """
    更新信号命中统计
    需要全局 signal_count 字典
    """
    # 这里需要知道当前 sec_id 和日期，假设全局变量 current_signal_sec_id, current_signal_date
    # 实际使用时请传递参数
    global signal_count
    try:
        key = (current_signal_date, current_signal_sec_id)
        if key not in signal_count:
            signal_count[key] = {"total": 0, 0: 0, 1: 0, "hit_0": 0, "hit_1": 0}
        signal_count[key]["total"] += 1
        signal_count[key][int(signal)] += 1
        if signal == 1:
            signal_count[key]["hit_1"] = signal_count[key].get("hit_1", 0) + int(hit)
        elif signal == 0:
            signal_count[key]["hit_0"] = signal_count[key].get("hit_0", 0) + int(hit)
    except Exception as e:
        pass  # 安全兜底

def print_signal_summary():
    """
    打印信号命中统计摘要
    """
    today = datetime.now().strftime("%Y-%m-%d")
    total = up = down = hit_up = hit_down = 0
    for (d, sid), stats in signal_count.items():
        if d != today:
            continue
        total += stats.get("total", 0)
        up += stats.get(1, 0)
        down += stats.get(0, 0)
        hit_up += stats.get("hit_1", 0)
        hit_down += stats.get("hit_0", 0)
    up_acc = (hit_up / up * 100) if up else 0
    down_acc = (hit_down / down * 100) if down else 0
    print(f"[信号统计] 今日信号总数: {total} | 上涨: {up} 命中: {hit_up} 命中率: {up_acc:.2f}% | 下跌: {down} 命中: {hit_down} 命中率: {down_acc:.2f}%")
# ====== ETF信号预测函数（实盘环境延迟评估）======
from collections import defaultdict, deque
prediction_cache = defaultdict(lambda: deque(maxlen=30))

import time
last_summary_time = time.time()
# 新增: 置信度过滤计数
filtered_signal_count = 0
filtered_signal_total = 0

def write_signal_stat():
    print("[保存] 写入每日信号统计 CSV...")
    print("[DEBUG] 当前 signal_count 条目数量:", len(signal_count))
    print("[DEBUG] 当前 signal_count 内容预览:")
    for i, ((date, sid), stats) in enumerate(signal_count.items()):
        if i < 10:
            print(f"  {date} | {sid} | {stats}")

    today = datetime.now().strftime("%Y-%m-%d")
    output_path = os.path.join(OUTPUT_PATH, f"signal_stat_{today.replace('-', '')}.csv")

    df_stat = pd.DataFrame([
        {
            "date": d,
            "symbol": sid,
            "total_count": stats["total"],
            "signal_0_count": stats[0],
            "signal_1_count": stats[1]
        }
        for (d, sid), stats in signal_count.items()
        if d == today
    ])

    if not df_stat.empty:
        total_signals = df_stat["total_count"].sum()
        total_signal_0 = df_stat["signal_0_count"].sum()
        total_signal_1 = df_stat["signal_1_count"].sum()
        etf_count = len(df_stat)
        avg_signals_per_etf = total_signals / etf_count if etf_count > 0 else 0
        avg_signal_0 = total_signal_0 / etf_count if etf_count > 0 else 0
        avg_signal_1 = total_signal_1 / etf_count if etf_count > 0 else 0

        total_row = pd.DataFrame([{
            "date": today,
            "symbol": "TOTAL",
            "total_count": total_signals,
            "signal_0_count": total_signal_0,
            "signal_1_count": total_signal_1
        }])
        average_row = pd.DataFrame([{
            "date": today,
            "symbol": "AVERAGE",
            "total_count": round(avg_signals_per_etf, 2),
            "signal_0_count": round(avg_signal_0, 2),
            "signal_1_count": round(avg_signal_1, 2)
        }])
        all_row = pd.DataFrame([{
            "date": today,
            "symbol": "ALL",
            "total_count": total_signals,
            "signal_0_count": total_signal_0,
            "signal_1_count": total_signal_1
        }])

        df_stat = pd.concat([total_row, average_row, all_row, df_stat], ignore_index=True)
        stat_rows = df_stat[df_stat["symbol"].isin(["ALL", "TOTAL", "AVERAGE"])]
        etf_rows = df_stat[~df_stat["symbol"].isin(["ALL", "TOTAL", "AVERAGE"])]
        etf_rows = etf_rows.sort_values(by="total_count", ascending=False)
        df_stat = pd.concat([stat_rows, etf_rows], ignore_index=True)
        df_stat.to_csv(output_path, index=False)
        print(f"[✓] 写入完成: {output_path}")
        print(f"[统计] 总信号数量: {total_signals}")
        print(f"[统计] 平均每支ETF信号数量: {avg_signals_per_etf:.2f}")
        print(f"[统计] 被置信度过滤的信号数量: {filtered_signal_total}")

        etf_stat_output = os.path.join(OUTPUT_PATH, f"etf_signal_detail_{today.replace('-', '')}.csv")
        etf_rows.to_csv(etf_stat_output, index=False)
        print(f"[✓] 每支ETF信号数量写入完成: {etf_stat_output}")

        pretty_output_path = os.path.join(OUTPUT_PATH, f"signal_stat_pretty_{today.replace('-', '')}.txt")
        with open(pretty_output_path, "w", encoding="utf-8") as f:
            header = f"{'date':<12} {'symbol':<10} {'total':>8} {'s0':>6} {'s1':>6}"
            f.write(header + "\n")
            f.write("-" * len(header) + "\n")
            for _, row in df_stat.iterrows():
                f.write(f"{row['date']:<12} {row['symbol']:<10} {int(row['total_count']):>8} {int(row['signal_0_count']):>6} {int(row['signal_1_count']):>6}\n")
        print(f"[✓] 美观格式写入完成: {pretty_output_path}")
    else:
        print("[!] 无信号统计数据，未生成 CSV")
        print(f"[统计] 被置信度过滤的信号数量: {filtered_signal_total}")
# ===== 统计保存与退出函数 =====
def save_statistics_and_exit():
    print("[保存] 写入每日信号统计 CSV...")
    write_signal_stat()
    # 如有必要，写入准确率文件（acc_hXXtYYY.csv）
    if 'model_id' in globals() and model_id is not None:
        predict_up = 0
        predict_down = 0
        hit_up = 0
        hit_down = 0
        true_up = 0
        true_down = 0
        for pred, true in zip(pred_list, true_list):
            if true == 1:
                true_up += 1
            elif true == 0:
                true_down += 1
            if pred == 1:
                predict_up += 1
                if true == 1:
                    hit_up += 1
            elif pred == 0:
                predict_down += 1
                if true == 0:
                    hit_down += 1
        prec_up = (hit_up / predict_up * 100) if predict_up else None
        prec_down = (hit_down / predict_down * 100) if predict_down else None
        total_correct = hit_up + hit_down
        total_count = predict_up + predict_down
        total_acc = total_correct / total_count * 100 if total_count else 0.0
        if total_count > 0:
            acc_path = os.path.join(OUTPUT_PATH, f"acc_h{HORIZON}t{int(THRESHOLD*1000):03d}.csv")
            acc_df = pd.DataFrame([{
                "acc": round(total_acc / 100, 4),
                "up_acc": round(prec_up / 100, 4) if prec_up is not None else 0,
                "down_acc": round(prec_down / 100, 4) if prec_down is not None else 0
            }])
            acc_df.to_csv(acc_path, index=False)
            print(f"[✓] 写入模型准确率文件: {acc_path}")

    print("[✓] 所有统计写入完成，准备退出...")
    exit(0)

# 项目根目录（In_Day_Trade）
PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))

# 添加 trader_api 所在路径
TRADER_API_PATH = os.path.join(PROJECT_ROOT, "trader_api")
if TRADER_API_PATH not in sys.path:
    sys.path.insert(0, TRADER_API_PATH)



# 直接导入模块
from trader_api import traderapi
from trader_api.tora_trader_sim import TraderSpi

import re
ROOT_PATH = PROJECT_ROOT

os.environ["IS_SERVER"] = "0"

# ===== 常用标准库 =====
import time
import threading
import pandas as pd
from datetime import datetime
from queue import Queue
from collections import deque
import joblib

import numpy as np


# ===== 写入中间文件：交易信号桥接器 =====
def submit_order_to_file(symbol: str, price: float, signal: int, prob: float = 0.5):
    """
    将交易信号写入中间文件供 TORA 实盘交易使用
    格式：timestamp,symbol,price,signal,signal_proba
    """
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"{now},{symbol},{price},{signal},{prob:.2f}\n"

    signal_path = os.path.join(OUTPUT_PATH, "trade_signal.txt")
    with open(signal_path, "a") as f:
        f.write(line)


# ===== 输出命名函数 =====
def threshold_to_str(threshold: float) -> str:
    threshold_str = f"{threshold:.10f}".rstrip('0').rstrip('.')
    if '.' in threshold_str:
        return threshold_str.split('.')[1]
    else:
        return '0'


# ===== 数据加载与特征工程模块 =====
from data_loader import lev2mdapi
from deprecated.preprocess_old import preprocess_data
from feature_engineering.base_features_etf import add_base_features_etf
from feature_engineering.rolling_features_etf import add_rolling_features_etf
from model.predict_etf import predict_signal_etf

# ===== 可选交易模块加载 =====
# 注意：交易接口初始化逻辑已移动到主程序入口处


# ===== 基础配置导入 =====
from config import SH_Securities, SZ_Securities, LOCAL_IF_ADDRESS, MULTICAST_ADDRESS

# ===== 路径与模型加载 =====
OUTPUT_PATH = os.path.join(ROOT_PATH, "output")
os.makedirs(OUTPUT_PATH, exist_ok=True)

# ===== 展示可用模型文件供用户选择 =====
model_list = sorted([f for f in os.listdir(OUTPUT_PATH) if f.startswith("model_h") and f.endswith(".pkl")])
model_map = {}
pattern = re.compile(r"model_h(\d+)t(\d+)\.pkl")
for i, fname in enumerate(model_list, 1):
    match = pattern.match(fname)
    if match:
        h = int(match.group(1))
        t_raw = match.group(2)
        t = float(f"0.{t_raw}")
        model_map[str(i)] = {"filename": fname, "h": h, "t": t}
        print(f" {i}. {fname}")

if not model_map:
    print("未找到可用模型文件，程序结束")
    sys.exit(1)

# ===== 用户选择模型编号并加载 =====
if len(sys.argv) > 1:
    # 命令行传参模式（rtmv1.py 调用用）
    model_filename = sys.argv[1]
    matches = pattern.match(model_filename)
    if not matches:
        print(f"[!] 无效模型文件名格式: {model_filename}")
        sys.exit(1)
    HORIZON = int(matches.group(1))
    THRESHOLD = float(f"0.{matches.group(2)}")
else:
    # 控制台交互模式（人工选择）
    selection = input("请输入要使用的模型编号：").strip()
    if selection not in model_map:
        print("[!] 无效选择")
        sys.exit(1)
    selected = model_map[selection]
    model_filename = selected["filename"]
    HORIZON = selected["h"]
    THRESHOLD = selected["t"]

# ===== 模型路径与 ID 构造 =====
t_str = threshold_to_str(THRESHOLD)
model_id = f"h{HORIZON}t{t_str}"
MODEL_PATH = os.path.join(OUTPUT_PATH, model_filename)


# ===== 输出文件路径定义 =====
predict_file = os.path.join(OUTPUT_PATH, f"predict_{model_id}.csv")
debug_file = os.path.join(OUTPUT_PATH, f"predict_debug_{model_id}.csv")
eval_file = os.path.join(OUTPUT_PATH, f"eval_{model_id}.csv")
acc_file = os.path.join(OUTPUT_PATH, f"acc_{model_id}.csv")

# ===== 模型加载与特征列提取 =====
model = joblib.load(MODEL_PATH)

# 手动指定特征顺序
MANUAL_FEATURE_LIST = [
    'BidPrice1', 'AskPrice1', 'mid', 'horizon', 'threshold', 'BidPx1', 'BidVolume1', 'AskVolume1', 'LastPrice',
    'mid_price_raw', 'mid_price', 'volume_imbalance', 'mid_return', 'price_return',
    'best_bid_qty', 'best_ask_qty', 'bid_ask_imbalance', 'mid_acceleration', 'price_volatility',
    'local_max', 'local_min', 'local_max_min_diff',
    'mid_price_mean_5', 'mid_price_std_5', 'mid_price_max_5', 'mid_price_min_5',
    'mid_return_mean_5', 'mid_return_std_5', 'mid_return_max_5', 'mid_return_min_5',
    'price_return_mean_5', 'price_return_std_5', 'price_return_max_5', 'price_return_min_5',
    'mid_price_mean_10', 'mid_price_std_10', 'mid_price_max_10', 'mid_price_min_10',
    'mid_return_mean_10', 'mid_return_std_10', 'mid_return_max_10', 'mid_return_min_10',
    'price_return_mean_10', 'price_return_std_10', 'price_return_max_10', 'price_return_min_10',
    'mid_price_mean_20', 'mid_price_std_20', 'mid_price_max_20', 'mid_price_min_20',
    'mid_return_mean_20', 'mid_return_std_20', 'mid_return_max_20', 'mid_return_min_20',
    'price_return_mean_20', 'price_return_std_20', 'price_return_max_20', 'price_return_min_20',]

# 尝试使用手动特征列表，如果出错则使用模型自带特征
try:
    test_df = pd.DataFrame(columns=MANUAL_FEATURE_LIST)
    try:
        test_df = test_df.astype(float)
    except ValueError as e:
        print("[特征验证失败] 手动特征列表存在非数值类型，详细信息:", e)
    _ = model.predict(test_df.fillna(0))
    FEATURE_LIST = MANUAL_FEATURE_LIST
    print("[✓] 使用手动指定特征列")
except Exception as e:
    print(f"[✗] 手动特征列验证失败，自动使用模型内特征: {e}")
    if hasattr(model, "get_booster"):
        FEATURE_LIST = model.get_booster().feature_names
    elif hasattr(model, "feature_name_"):
        FEATURE_LIST = model.feature_name_
    else:
        raise ValueError("模型不包含特征名信息，且手动列表验证失败")

# ===== 全局缓存 =====
snapshot_queue = Queue()
future_snapshots_map = {}
total_eval_count = correct_eval_count = 0
pred_list, true_list = [], []

def predict_etf(now_time, sec_id, mid_price, signal, horizon):
    """
    实盘环境下的ETF信号预测与延迟评估
    now_time: 当前时间 (datetime)
    sec_id: 证券ID
    mid_price: 当前中间价
    signal: 预测信号 (0/1)
    horizon: 延迟秒数
    """
    # 缓存当前 mid_price 和预测信号
    prediction_cache[sec_id].append({
        "timestamp": now_time,
        "mid_price": mid_price,
        "signal": signal,
    })

    # 检查缓存中是否有满足延迟条件的记录
    for item in list(prediction_cache[sec_id]):
        delta = (now_time - item["timestamp"]).total_seconds()
        if delta >= horizon:
            future_price = mid_price
            ret = (future_price - item["mid_price"]) / item["mid_price"] if item["mid_price"] != 0 else 0
            hit = (item["signal"] == 1 and ret > 0) or (item["signal"] == 0 and ret <= 0)
            # 设置全局变量以便 update_signal_count 使用
            global current_signal_sec_id, current_signal_date
            current_signal_sec_id = sec_id
            current_signal_date = now_time.strftime("%Y-%m-%d")
            update_signal_count(item["signal"], hit)
            prediction_cache[sec_id].remove(item)


# ===== 推理线程：将 snapshot 数据转为信号并记录 =====
def prediction_loop():
    global filtered_signal_count, filtered_signal_total
    from collections import deque
    buffer_window = deque(maxlen=100)
    snapshot_counter = 0
    last_time = time.time()
    # ==== 推理累计统计变量 ====
    pred_counter = 0
    signal_1_total = 0
    signal_0_total = 0
    last_pred_log_time = time.time()
    # ==== 每分钟详细输出恢复 ====
    total_predict_count = 0
    last_predict_log_time = time.time()
    # ==== 新增: 预测准确率统计 ====
    # 控制实盘推理频率，确保与训练的 horizon 保持一致（单位：秒）
    from datetime import datetime, timedelta
    last_predict_time = None

    global last_summary_time
    while True:
        while not snapshot_queue.empty():
            snap = snapshot_queue.get()
            if DEBUG_MODE:
                print("[DEBUG] snapshot keys:", list(snap.keys()))
            buffer_window.append(snap)
            snapshot_counter += 1

        # 非交易时段跳过推理（09:30~15:00）
        now_time = datetime.now().time()
        if now_time < datetime.strptime("09:30", "%H:%M").time() or now_time > datetime.strptime("15:00", "%H:%M").time():
            buffer_window.clear()
            time.sleep(0.2)
            continue

        if len(buffer_window) >= 30:
            # 控制实盘推理频率，确保与训练的 horizon 保持一致（单位：秒）
            now = datetime.now()
            if last_predict_time is not None:
                elapsed = (now - last_predict_time).total_seconds()
                if elapsed < HORIZON:
                    time.sleep(0.05)
                    continue  # 跳过本轮，等待间隔时间满足
            try:
                df = pd.DataFrame(buffer_window)
                df.columns = df.columns.str.strip()

                # 补齐关键列，防止推理错误
                required_cols = ['DataTimeStamp', 'SecurityID', 'LastPrice']
                for col in required_cols:
                    if col not in df.columns:
                        print(f"[警告] 缺失关键列：{col}，已补NaN")
                        df[col] = np.nan

                if DEBUG_MODE:
                    log(f"df.columns: {df.columns.tolist()}", level="DEBUG")
                # ===== 统一降采样逻辑，保持与训练/验证阶段一致 =====
                df["DataTimeStamp"] = pd.to_datetime(df["DataTimeStamp"], errors="coerce")
                df = df.dropna(subset=["DataTimeStamp"])
                df = df.sort_values("DataTimeStamp")
                df = df.groupby(df["DataTimeStamp"].dt.floor("S")).first().reset_index(drop=True)

                df = preprocess_data(df)
                df = add_base_features_etf(df)
                df = add_rolling_features_etf(df)

                # 调试输出：特征列中是否存在 SecurityID
                log("特征列中是否存在 SecurityID：" + str("SecurityID" in df.columns), level="DEBUG")

                # 缺失特征统一补零
                for feat in FEATURE_LIST:
                    if feat not in df.columns:
                        df[feat] = 0

                df = df.replace([float('inf'), -float('inf')], pd.NA).fillna(0)
                if df.empty:
                    buffer_window.clear()
                    continue

                # 兼容 rolling 后缺失 DataTimeStamp 的情况
                if 'DataTimeStamp' not in df.columns and 'SecondStamp' in df.columns:
                    df['DataTimeStamp'] = df['SecondStamp']  # 使用聚合后的秒级时间戳兜底

                # 调试：检查 SecurityID 是否在 df.columns
                if "SecurityID" not in df.columns:
                    log("当前 df.columns 缺少 SecurityID:" + str(df.columns.tolist()), level="DEBUG")
                    raise KeyError("SecurityID 不存在，可能在 rolling 特征过程中丢失")

                # === 模型推理部分重构，保留 meta 信息 ===
                try:
                    # 提取用于追踪的 meta 信息（如 SecurityID、时间戳、最新价等）
                    meta = df[['DataTimeStamp', 'SecurityID', 'LastPrice']].copy()
                except KeyError as e:
                    log(f"推理异常 meta 提取失败: {e}")
                    meta = pd.DataFrame(columns=['DataTimeStamp', 'SecurityID', 'LastPrice'])

                # 构造模型输入特征
                X = df[FEATURE_LIST].copy()

                # 执行推理
                y_pred = model.predict(X)

                # 拼接回 meta 数据，避免 SecurityID 丢失
                result_df = meta.copy()
                result_df['signal'] = y_pred

                # 增加 signal_proba 字段（如有 predict_proba）
                if hasattr(model, "predict_proba"):
                    prob = model.predict_proba(X)[:, 1]
                    result_df['signal_proba'] = prob
                else:
                    result_df['signal_proba'] = 0.5

                # 优先使用 BidPx1，其次 LastPrice
                result_df['mid_price'] = np.where(df.get('BidPx1', 0) > 0, df.get('BidPx1', 0), meta['LastPrice'])
                result_df['mid'] = result_df['mid_price']

                # 若后续处理使用 df，请统一使用 result_df 替代
                df = result_df

                # 保存预测结果和 debug 数据
                df[['DataTimeStamp', 'SecurityID', 'mid_price', 'signal']].to_csv(
                    predict_file, mode='a', index=False, header=not os.path.exists(predict_file))

                debug_df = df.copy()
                debug_df.to_csv(debug_file, mode='a', index=False, header=not os.path.exists(debug_file))

                # ==== 预测准确率统计逻辑 ====

                # 写入缓存用于后续评估 & 实盘下单
                for i in range(len(df)):
                    prob = df.loc[i, "signal_proba"]
                    # 弱信号过滤逻辑
                    if abs(prob - 0.5) < 0.1:
                        filtered_signal_count += 1
                        filtered_signal_total += 1
                        continue  # 弱信号，跳过下单与统计

                    # groupby("SecurityID") 操作前确保 SecurityID 在列中
                    if "SecurityID" not in df.columns:
                        df = df.reset_index()  # 确保从索引还原回来

                    sid = df.loc[i, "SecurityID"]
                    now_time = df.loc[i, "DataTimeStamp"]
                    mid_price = df.loc[i, "mid"]
                    signal = int(df.loc[i, "signal"])
                    # 实盘信号预测与延迟评估
                    predict_etf(now_time, sid, mid_price, signal, HORIZON)

                    # === 实盘交易信号写入中间文件（延迟控制在毫秒级）===
                    symbol = sid
                    price = mid_price
                    prob_val = df.loc[i, "signal_proba"]
                    if signal in [0, 1]:
                        submit_order_to_file(symbol=symbol, price=price, signal=signal, prob=prob_val)

                # ==== 每分钟输出一次推理信号总数 ====
                total_predict_count += len(df)
                if time.time() - last_predict_log_time > 60:
                    log(f"[ETF][PREDICT] 最近一分钟预测信号数量：{total_predict_count} 条")
                    total_predict_count = 0
                    last_predict_log_time = time.time()

                # === signal=1/0 分布累计统计（节流打印） ===
                n1 = (df['signal'] == 1).sum()
                n0 = (df['signal'] == 0).sum()
                signal_1_total += n1
                signal_0_total += n0
                pred_counter += len(df)
                buffer_window.clear()
                # 控制实盘推理频率，确保与训练的 horizon 保持一致（单位：秒）
                last_predict_time = now
            except Exception as e:
                log(f"推理错误: {e}")
                buffer_window.clear()

        # 每分钟输出监控信息
        if time.time() - last_time > 60:
            log(f"snapshot数量/分钟: {snapshot_counter}")
            snapshot_counter = 0
            last_time = time.time()
            # ==== 每分钟节奏输出 signal 统计 ====
            log(f"最近一分钟共预测 {pred_counter} 条，signal=1: {signal_1_total}，signal=0: {signal_0_total}，被过滤: {filtered_signal_count}")
            pred_counter = 0
            signal_1_total = 0
            signal_0_total = 0
            filtered_signal_count = 0

        # 定时输出信号统计摘要
        if time.time() - last_summary_time >= 60:
            print_signal_summary()
            last_summary_time = time.time()
        time.sleep(0.2)

# ===== 评估线程：使用 mid price 模拟未来表现并判断预测正确性 =====
def evaluation_loop():
    """
    实时评估预测信号的准确率，确保评估点为真实 HORIZON 秒后的快照。
    逻辑说明：
      1. 每轮主循环，将最新的有 signal 字段的快照入队 eval_queue，记录入队时间。
      2. eval_queue 缓存待评估样本，只有当当前时间 >= 入队时间 + HORIZON 秒才进行评估。
      3. 评估时，严格查找 HORIZON 秒后首个 future snapshot，避免 deque 长度不足 fallback 到 hist[-1] 的问题。
      4. 保留准确率输出与 acc 文件写入逻辑不变。
    # 此函数在后台持续运行，根据缓存快照进行延迟评估，计算模型预测准确率，并定期写入日志与统计结果。
    """
    global total_eval_count, correct_eval_count
    first_acc_write = True
    from datetime import timedelta
    # 用于缓存每个标的的历史快照，用于构造 now 与 future
    eval_queue = []
    skipped_eval_count = 0
    # 用于控制跳过样本提示输出频率（每分钟一次）
    last_eval_log_time = time.time()
    last_zero_delta_log_time = 0
    predicted_signals = []
    true_labels = []

    # === 恢复 eval.csv 日志输出文件路径与目录创建 ===
    eval_file = os.path.join(OUTPUT_PATH, f"eval_{model_id}.csv")
    os.makedirs(OUTPUT_PATH, exist_ok=True)

    # ====== 初始化准确率统计变量，避免未定义报错 ======
    total_acc = 0.0
    total_count = 0
    prec_up = None
    prec_down = None

    # 主评估循环，每次遍历所有标的的 future 快照，延迟评估当前预测是否准确
    while True:
        # ========== 初始化准确率统计变量 ==========
        predict_up = 0
        predict_down = 0
        hit_up = 0
        hit_down = 0
        true_up = 0
        true_down = 0
        # total_count/total_acc/prec_up/prec_down 已在循环前初始化，避免未赋值
        # 其它变量后续根据统计得出
        now_time = datetime.now()
        # 1. 入队当前 snapshot 中最新有 signal 的样本
        for sid, queue in future_snapshots_map.items():
            if not queue:
                continue
            try:
                row = queue[-1]
                if 'signal' not in row:
                    continue
                # 入队，记录 signal, mid, 入队时间
                eval_queue.append({
                    "sid": sid,
                    "signal": int(row["signal"]),
                    "mid": row["mid"],
                    "start_time": pd.to_datetime(row["DataTimeStamp"])
                })
            except Exception as e:
                log(f"[入队错误] {e}")

        # 2. 遍历 eval_queue，延迟 HORIZON 秒后进行评估
        updated_queue = []
        for item in eval_queue:
            sid = item["sid"]
            signal = item["signal"]
            start_time = item["start_time"]
            mid_now = item["mid"]
            if sid not in future_snapshots_map or not future_snapshots_map[sid]:
                updated_queue.append(item)
                continue
            target_time = start_time + timedelta(seconds=HORIZON)
            # 在队列中向后查找时间最接近 horizon 秒后的 future 快照（最接近目标时间）
            future_mid = None
            for snap in future_snapshots_map[sid]:
                if pd.to_datetime(snap.get("DataTimeStamp", start_time)) >= target_time:
                    future_mid = snap.get("mid", None)
                    break
            if future_mid is None:
                updated_queue.append(item)
                continue
            # 取队列中最早的快照作为 now，对其进行评估
            if mid_now == 0:
                continue
            # 计算 now 到 future 的收益率，用于判断实际涨跌
            ret = (future_mid - mid_now) / mid_now
            # 输出调试信息，每次都输出
            print(f"[调试] {sid} now={mid_now} future={future_mid} ret={ret:.5f} start_t={start_time} future_t={target_time}")
            # 涨跌幅不明显则忽略
            if abs(ret) < THRESHOLD:
                skipped_eval_count += 1
                continue
            true_label = 1 if ret > 0 else 0
            # 读取模型在 now 时刻对该标的的预测信号（0 或 1）
            pred_label = signal
            success = int(pred_label == true_label)
            total_eval_count += 1
            correct_eval_count += success
            pred_list.append(pred_label)
            true_list.append(true_label)
            predicted_signals.append(pred_label)
            true_labels.append(true_label)
            # 将当前评估结果追加写入日志文件（包括预测/真实/是否命中）
            with open(eval_file, "a") as f:
                if f.tell() == 0:
                    f.write("DataTimeStamp,SecurityID,pred,true,success\n")
                f.write(f"{start_time},{sid},{pred_label},{true_label},{success}\n")
            # 控制台日志用于调试确认评估文件写入
            print(f"[✓] 评估日志记录: {start_time}, {sid}, pred={pred_label}, true={true_label}, success={success}")
        # 更新 eval_queue，仅保留未到评估时间或未找到 future 的项
        eval_queue = updated_queue

        # === 计算准确率 ===
        for pred, true in zip(predicted_signals, true_labels):
            if true == 1:
                true_up += 1
            elif true == 0:
                true_down += 1
            if pred == 1:
                predict_up += 1
                if true == 1:
                    hit_up += 1
            elif pred == 0:
                predict_down += 1
                if true == 0:
                    hit_down += 1

        # 精确率
        if predict_up:
            prec_up = hit_up / predict_up * 100
        if predict_down:
            prec_down = hit_down / predict_down * 100

        # 召回率
        recall_up = hit_up / true_up * 100 if true_up else None
        recall_down = hit_down / true_down * 100 if true_down else None

        # 总体准确率
        total_correct = hit_up + hit_down
        total_count = predict_up + predict_down
        total_acc = total_correct / total_count * 100 if total_count else 0.0

        # 每分钟输出一次统计准确率，包括上涨/下跌的预测数量、命中数量、精确率、召回率等
        if time.time() - last_eval_log_time > 60 and predicted_signals:
            print("[准确率统计]")
            if predict_up:
                print(f"  上涨 - 预测: {predict_up}, 命中: {hit_up}, 实际上涨: {true_up}, 精确率: {prec_up:.2f}%, 召回率: {recall_up:.2f}%")
            else:
                print("  上涨 - 无预测")
            if predict_down:
                print(f"  下跌 - 预测: {predict_down}, 命中: {hit_down}, 实际下跌: {true_down}, 精确率: {prec_down:.2f}%, 召回率: {recall_down:.2f}%")
            else:
                print("  下跌 - 无预测")
            print(f"  总体准确率: {total_acc:.2f}% ({total_correct}/{total_count})")
            last_eval_log_time = time.time()

        # 写入 acc_ret 文件（无论是否在前一分钟写入过控制台统计，都能写入 CSV 文件）
        acc_ret_path = os.path.join(OUTPUT_PATH, f"acc_{model_id}.csv")
        acc_ret_df = pd.DataFrame([{
            "acc": round(total_acc / 100, 4) if total_count else 0.0,
            "up_acc": round(prec_up / 100, 4) if prec_up is not None else 0,
            "down_acc": round(prec_down / 100, 4) if prec_down is not None else 0
        }])
        acc_ret_df.to_csv(acc_ret_path, index=False)
        if first_acc_write:
            print(f"[✓] 启动评估写入: {acc_ret_path}")
            first_acc_write = False

        time.sleep(0.2)

# ======== 批量预测并输出涨跌准确率统计工具函数（回测/调试用）========
def predict_and_trade(df_signal, model, feature_cols):
    """
    对 df_signal 批量预测，并输出上涨/下跌预测准确率（仅当 future_mid_price 可用时）。
    要求 df_signal 包含 future_mid_price, now_mid_price 列。
    """
    # 预测
    X = df_signal[feature_cols].copy()
    predicted_signals = model.predict(X)
    df_signal = df_signal.copy()
    df_signal["predicted_signal"] = predicted_signals

    # === 计算 future_return ===
    # 确保 future_mid_price 来源于未来 mid_price，而非当前 mid_price 复制
    if "future_mid_price" in df_signal.columns and "now_mid_price" in df_signal.columns:
        df_signal["future_return"] = df_signal["future_mid_price"] / df_signal["now_mid_price"] - 1
    else:
        print("[警告] 缺失 future_mid_price 或 now_mid_price 列，无法统计涨跌准确率")
        return df_signal

    # === 统计预测准确率（仅回测或未来数据已知时使用） ===
    correct_up = correct_down = predict_up = predict_down = real_up = real_down = 0

    for pred, ret in zip(predicted_signals, df_signal['future_return']):
        if pred == 1:
            predict_up += 1
            if ret > 0:
                correct_up += 1
        elif pred == 0:
            predict_down += 1
            if ret <= 0:
                correct_down += 1

        if ret > 0:
            real_up += 1
        else:
            real_down += 1

    if predict_up + predict_down > 0:
        print(f"[准确率统计]")
        if predict_up > 0:
            print(f"- 上涨信号: 预测数量 = {predict_up}, 命中数量 = {correct_up}, 真实上涨数量 = {real_up}")
            print(f"    精确率（Precision）: {correct_up / predict_up:.2%}")
            print(f"    召回率（Recall）   : {correct_up / (real_up + 1e-9):.2%}")
        if predict_down > 0:
            print(f"- 下跌信号: 预测数量 = {predict_down}, 命中数量 = {correct_down}, 真实下跌数量 = {real_down}")
            print(f"    精确率（Precision）: {correct_down / predict_down:.2%}")
            print(f"    召回率（Recall）   : {correct_down / (real_down + 1e-9):.2%}")
    return df_signal

# ===== 行情 SPI 接入实现 =====
class Lev2MdSpi(lev2mdapi.CTORATstpLev2MdSpi):
    def __init__(self, api):
        super().__init__()
        self.api = api

    def OnFrontConnected(self):
        print("[行情] 已连接")
        login = lev2mdapi.CTORATstpReqUserLoginField()
        self.api.ReqUserLogin(login, 1)

    def OnRspUserLogin(self, p1, p2, *_):
        if p2['ErrorID'] == 0:
            print("[行情] 登录成功")
            self.api.SubscribeMarketData(SH_Securities, lev2mdapi.TORA_TSTP_EXD_SSE)
            self.api.SubscribeMarketData(SZ_Securities, lev2mdapi.TORA_TSTP_EXD_SZSE)
            self.api.SubscribeTransaction(SH_Securities, lev2mdapi.TORA_TSTP_EXD_SSE)
            self.api.SubscribeTransaction(SZ_Securities, lev2mdapi.TORA_TSTP_EXD_SZSE)
            self.api.SubscribeOrderDetail(SH_Securities, lev2mdapi.TORA_TSTP_EXD_SSE)
            self.api.SubscribeOrderDetail(SZ_Securities, lev2mdapi.TORA_TSTP_EXD_SZSE)
        else:
            print(f"[行情] 登录失败: {p2['ErrorMsg']}")

    def OnRtnMarketData(self, p, *_):
        snapshot_dict = {
            "DataTimeStamp": datetime.now(),
            "SecurityID": p.get("SecurityID", b"UNKNOWN").decode() if isinstance(p.get("SecurityID", b"UNKNOWN"), bytes) else p.get("SecurityID", "UNKNOWN"),
            "PreClosePrice": p.get("PreClosePrice", 0),
            "OpenPrice": p.get("OpenPrice", 0),
            "HighestPrice": p.get("HighestPrice", 0),
            "LowestPrice": p.get("LowestPrice", 0),
            "UpperLimitPrice": p.get("UpperLimitPrice", 0),
            "LowerLimitPrice": p.get("LowerLimitPrice", 0),
            "LastPrice": p.get("LastPrice", 0),
            "BidPrice1": p.get("BidPrice1", 0),
            "BidVolume1": p.get("BidVolume1", 0),
            "AskPrice1": p.get("AskPrice1", 0),
            "AskVolume1": p.get("AskVolume1", 0)
        }
        # mid 字段补充
        snapshot_dict["mid"] = snapshot_dict.get("BidPrice1", 0) or snapshot_dict.get("LastPrice", 0)
        snapshot_queue.put(snapshot_dict)
        # ====== 新增逻辑：写入 future_snapshots_map ======
        symbol = snapshot_dict["SecurityID"]
        if symbol not in future_snapshots_map:
            from collections import deque
            future_snapshots_map[symbol] = deque(maxlen=HORIZON + 5)
        now = snapshot_dict["DataTimeStamp"]
        # 追加 future_snapshots_map 记录（与 snapshot_dict 构造后立即执行，和 snapshots_map 同级）
        future_snapshots_map[symbol].append({
            "DataTimeStamp": now,
            "mid": snapshot_dict["mid"]
        })

# ===== 主函数入口 =====
if __name__ == "__main__":
    print("TORA API Version:", lev2mdapi.CTORATstpLev2MdApi_GetApiVersion())
    api = lev2mdapi.CTORATstpLev2MdApi_CreateTstpLev2MdApi(lev2mdapi.TORA_TSTP_MST_MCAST, True)
    spi = Lev2MdSpi(api)
    api.RegisterSpi(spi)
    api.RegisterMulticast(MULTICAST_ADDRESS, LOCAL_IF_ADDRESS, "")
    api.Init()

    # ===== 可选交易模块加载（主程序入口处）=====
    if ENABLE_TRADING:
        # 注意：此为交易 SPI，避免与行情 SPI 混淆
        # 创建交易接口对象
        # pszFlowPath为私有流和公有流文件存储路径，若订阅私有流和公有流且创建多个接口实例，每个接口实例应配置不同的路径
        # bEncrypt为网络数据是否加密传输，考虑数据安全性，建议以互联网方式接入的终端设置为加密传输
        api_trading = traderapi.CTORATstpTraderApi.CreateTstpTraderApi('./flow', False)

        # 创建交易回调对象
        trading_spi = TraderSpi(api_trading)

        # 注册交易回调接口
        api_trading.RegisterSpi(trading_spi)

        # 注册单个交易前置服务地址
        api_trading.RegisterFront('tcp://210.14.72.21:4400')
        # 注册多个交易前置服务地址，用逗号隔开
        # api_trading.RegisterFront('tcp://10.0.1.101:6500,tcp://10.0.1.101:26500')
        # 注册名字服务器地址，支持多服务地址逗号隔开
        # api_trading.RegisterNameServer('tcp://10.0.1.101:52370')
        # api_trading.RegisterNameServer('tcp://10.0.1.101:52370,tcp://10.0.1.101:62370')

        # 订阅私有流
        api_trading.SubscribePrivateTopic(traderapi.TORA_TERT_QUICK)
        # 订阅公有流
        api_trading.SubscribePublicTopic(traderapi.TORA_TERT_QUICK)

        # 启动交易接口
        api_trading.Init()
        print("[交易] 实盘交易接口已初始化并启动")

    # 新增: 手动回车退出线程
    def input_exit_watch():
        input("[手动退出] 按 Enter 键保存信号并退出...\n")
        print("[退出] 接收到手动回车，正在保存信号统计...")
        save_statistics_and_exit()

    threading.Thread(target=prediction_loop, daemon=True).start()
    threading.Thread(target=evaluation_loop, daemon=True).start()
    threading.Thread(target=input_exit_watch, daemon=True).start()

    # 主线程循环，自动退出逻辑
    while True:
        time.sleep(0.2)
        # 自动退出逻辑：收盘后退出
        if datetime.now().time() > datetime.strptime("15:01", "%H:%M").time():
            print("[自动退出] 已过收盘时间，保存并退出")
            save_statistics_and_exit()
# ====== 行内预测准确率监控工具函数（可用于DataFrame逐行预测调试）======
def line_predict_with_acc_monitor(df, model, feature_cols, target_col="target", label_names=None, step=10):
    """
    对 DataFrame 逐行预测，并每 step 条打印一次累计准确率和各类 recall。
    label_names: ["下跌", "上涨"] 或 None，需与标签实际一致。
    """
    from sklearn.metrics import classification_report, accuracy_score
    y_true_all = []
    y_pred_all = []
    # 新增信号统计变量
    signal_stats = {'total': 0, 'correct_up': 0, 'correct_down': 0, 'up': 0, 'down': 0}
    for i, row in enumerate(df.iterrows()):
        try:
            y_true = row[1][target_col]
            y_pred = model.predict(row[1][feature_cols].values.reshape(1, -1))[0]
            y_true_all.append(y_true)
            y_pred_all.append(y_pred)
            # 统计信号
            signal_stats['total'] += 1
            # 这里假设上涨:1, 下跌:0
            if y_pred == 1:
                signal_stats['up'] += 1
                if y_true == 1:
                    signal_stats['correct_up'] += 1
            elif y_pred == 0:
                signal_stats['down'] += 1
                if y_true == 0:
                    signal_stats['correct_down'] += 1

            # 仅每10条打印一次统计信息
            # 控制实盘推理频率，确保与训练的 horizon 保持一致（单位：秒）
            if signal_stats['total'] % 10 == 0:
                up_acc = signal_stats['correct_up'] / signal_stats['up'] if signal_stats['up'] else 0
                down_acc = signal_stats['correct_down'] / signal_stats['down'] if signal_stats['down'] else 0
                total_acc = (signal_stats['correct_up'] + signal_stats['correct_down']) / (signal_stats['up'] + signal_stats['down']) if (signal_stats['up'] + signal_stats['down']) else 0
                print(f"[实时准确率] 总: {total_acc:.2%} | 上涨: {up_acc:.2%} | 下跌: {down_acc:.2%}")
            # 保留原有日志逻辑，但注释掉
            # if (i + 1) % step == 0:
            #     acc = accuracy_score(y_true_all, y_pred_all)
            #     print(f"[累计预测] 当前样本数: {i+1}, 总准确率: {acc:.4f}")
            #     if label_names is not None:
            #         report = classification_report(y_true_all, y_pred_all, target_names=label_names, output_dict=True, zero_division=0)
            #         acc_down = report.get(label_names[0], {}).get("recall", 0)
            #         acc_up = report.get(label_names[1], {}).get("recall", 0)
            #     else:
            #         report = classification_report(y_true_all, y_pred_all, output_dict=True, zero_division=0)
            #         acc_down = report.get("0", {}).get("recall", 0)
            #         acc_up = report.get("1", {}).get("recall", 0)
            #     print(f"[上涨Recall]: {acc_up:.4f}, [下跌Recall]: {acc_down:.4f}, [总Acc]: {acc:.4f}")
        except Exception as e:
            continue  # 或记录日志