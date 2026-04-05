# ====== 新增: 过滤信号全局变量 ======
_last_filtered_empty = None  # 全局，追踪上次 filtered_predict 是否为空
cooldown_log_time = {}      # 全局，记录每个 symbol 上次冷却日志输出时间
# === 写入 acc_hXXtYYY.csv 文件用于 rtmv2 模型评估 ===
# 无论是否实盘交易，若存在预测统计数据即写入
#!/usr/bin/python
# -*- coding: UTF-8 -*-
spi_trading = None  # 用于交易 SPI

# ===== 统一标准库和通用依赖导入部分 =====
import os
import re
import signal
import sys
import threading
import time
from collections import deque, defaultdict
from datetime import datetime
from queue import Queue


# ===== 第三方库 =====
import joblib
import numpy as np
import pandas as pd


# ===== 项目内模块 =====
#
from data_loader import lev2mdapi
from deprecated.preprocess_old import preprocess_data
from feature_engineering.base_features_etf import add_base_features_etf
from feature_engineering.rolling_features_etf import add_rolling_features_etf
from config import SH_Securities, SZ_Securities, LOCAL_IF_ADDRESS, MULTICAST_ADDRESS

DEBUG_MODE = True  # 设置为 True 可启用调试信息

# ====== 全局变量与配置（移动到文件最前面） ======
# 控制相近时间内重复信号的评估记录（用于 real_move_analysis 去重）
last_analysis_time = {}  # key = SecurityID, value = datetime
# ====== 置信度过滤参数 ======
# 若置信度距离0.5小于该值，则认为信号不可靠，予以过滤
CONF_FILTER = 0.0
# 项目根目录（In_Day_Trade）
PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))

# 添加 trader_api 所在路径
TRADER_API_PATH = os.path.join(PROJECT_ROOT, "trader_api")
if TRADER_API_PATH not in sys.path:
    sys.path.insert(0, TRADER_API_PATH)

ROOT_PATH = PROJECT_ROOT

os.environ["IS_SERVER"] = "0"

# ===== 写入中间文件：交易信号桥接器 =====
# 信号文件写入锁
signal_file_lock = threading.Lock()

# ===== 输出命名函数 =====
def threshold_to_str(threshold: float) -> str:
    threshold_str = f"{threshold:.10f}".rstrip('0').rstrip('.')
    if '.' in threshold_str:
        return threshold_str.split('.')[1]
    else:
        return '0'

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
    'price_return_mean_20', 'price_return_std_20', 'price_return_max_20', 'price_return_min_20',
    'is_last_below_bid1',
    'lastprice_diff_ratio',
    'mid_last_spread',
    'bid_pressure_ratio',
    'neg_return_ratio_5',
    'neg_return_ratio_10',
    'neg_return_ratio_20'
]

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

# ====== 新增: 待评估信号队列 ======
pending_evaluation_queue = []
# ====== 新增: 被置信度过滤待评估信号队列 ======
filtered_pending_queue = []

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

# ========== 中断信号处理 ========== #
def handle_exit(signum, frame):
    print("[退出] 接收到中断信号，准备保存统计结果...")
    save_statistics_and_exit()

signal.signal(signal.SIGINT, handle_exit)
# 新增: 记录每日每只ETF信号数量及信号分布
signal_count = {}  # key = (date, symbol), value = {"total": int, 0: int, 1: int, ...}

# ====== 信号命中统计与摘要输出 ======
def update_signal_count(signal, hit, sec_id, date):
    """
    更新信号命中统计
    需要全局 signal_count 字典
    """
    global signal_count
    try:
        key = (date, sec_id)
        if key not in signal_count:
            signal_count[key] = {
                "total": 0, 0: 0, 1: 0, "hit_0": 0, "hit_1": 0,
                "true_up": 0, "true_down": 0,
                "hit_true_up": 0, "hit_true_down": 0
            }
        signal_count[key]["total"] += 1
        signal_count[key][int(signal)] += 1
        if signal == 1:
            signal_count[key]["hit_1"] = signal_count[key].get("hit_1", 0) + int(hit)
        elif signal == 0:
            signal_count[key]["hit_0"] = signal_count[key].get("hit_0", 0) + int(hit)
    except Exception as e:
        pass  # 安全兜底

real_move_analysis_records = []  # 记录真实上涨/下跌发生时模型的预测行为

def print_signal_summary():
    today = datetime.now().strftime("%Y-%m-%d")

    # 初始化统计变量
    market_up = market_down = 0
    signal_1_total = signal_0_total = 0
    hit_true_up = hit_true_down = 0

    # 遍历 signal_count 统计信息
    for (d, sid), stats in signal_count.items():
        if d != today:
            continue

        market_up += stats.get("true_up", 0)
        market_down += stats.get("true_down", 0)

        signal_1_total += stats.get(1, 0)
        signal_0_total += stats.get(0, 0)
        hit_true_up += stats.get("hit_true_up", 0)
        hit_true_down += stats.get("hit_true_down", 0)

    error_up = signal_1_total - hit_true_up
    error_down = signal_0_total - hit_true_down

    prec_up = hit_true_up / signal_1_total if signal_1_total else 0
    prec_down = hit_true_down / signal_0_total if signal_0_total else 0
    total_prec = (hit_true_up + hit_true_down) / (signal_1_total + signal_0_total) if (signal_1_total + signal_0_total) else 0

    print("[市场行情统计]")
    print(f"市场上涨次数: {market_up}")
    print(f"市场下跌次数: {market_down}")
    print("[模型预测统计]")
    print(f"预测上涨: {signal_1_total} | 命中: {hit_true_up} | 错误: {error_up} | 精准率: {prec_up:.2%}")
    print(f"预测下跌: {signal_0_total} | 命中: {hit_true_down} | 错误: {error_down} | 精准率: {prec_down:.2%}")
    print(f"总精准率: {total_prec:.2%}")

#
# ====== ETF信号预测函数（实盘环境延迟评估）======
prediction_cache = defaultdict(lambda: deque(maxlen=30))

last_summary_time = time.time()
# 新增: 置信度过滤计数
filtered_signal_count = 0
filtered_signal_total = 0

# ===== 统计保存与退出函数 =====
def save_statistics_and_exit():
    print("[保存] 写入每日信号统计 CSV...")
    if DEBUG_MODE:
        print("[DEBUG] 当前 signal_count 条目数量:", len(signal_count))
        print("[DEBUG] 当前 signal_count 内容预览:")
        for i, ((date, sid), stats) in enumerate(signal_count.items()):
            if i < 10:
                print(f"  {date} | {sid} | {stats}")
    today = datetime.now().strftime("%Y-%m-%d")
    try:
        _write_signal_statistics(today)
    except Exception as e:
        print(f"[!] 写信号统计异常: {e}")
    try:
        _write_accuracy_file()
    except Exception as e:
        print(f"[!] 写准确率文件异常: {e}")
    try:
        _write_real_move_analysis()
    except Exception as e:
        print(f"[!] 写真实涨跌行为分析异常: {e}")
    # _write_filtered_predict 已不再使用全局变量写入，当前调用无效，已移除
    print("[✓] 所有统计写入完成，准备退出...")
    exit(0)

'''
汇总并写入所有 ETF 的信号预测统计结果。
包括：
- 每支 ETF 的信号数量、预测分布（signal=0/1）、命中情况；
- 实际未来涨跌数量、命中真实走势数量；
- 输出 CSV 文件供分析使用；
- 同时输出格式化 TXT 文件，便于人工快速浏览。
'''
def _write_signal_statistics(today):
    filename = f"signal_stat_h{HORIZON}t{int(THRESHOLD*1000):03d}.csv"
    output_path = os.path.join(OUTPUT_PATH, filename)
    df_stat = pd.DataFrame([
        {
            "date": d,
            "symbol": sid,
            "total_count": stats["total"],
            "signal_0_count": stats[0],
            "signal_1_count": stats[1],
            "true_up": stats.get("true_up", 0),
            "true_down": stats.get("true_down", 0),
            "hit_true_up": stats.get("hit_true_up", 0),
            "hit_true_down": stats.get("hit_true_down", 0)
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

        total_true_up = df_stat["true_up"].sum()
        total_true_down = df_stat["true_down"].sum()
        total_hit_true_up = df_stat["hit_true_up"].sum()
        total_hit_true_down = df_stat["hit_true_down"].sum()

        total_row = pd.DataFrame([{
            "date": today,
            "symbol": "TOTAL",
            "total_count": total_signals,
            "signal_0_count": total_signal_0,
            "signal_1_count": total_signal_1,
            "true_up": total_true_up,
            "true_down": total_true_down,
            "hit_true_up": total_hit_true_up,
            "hit_true_down": total_hit_true_down
        }])
        average_row = pd.DataFrame([{
            "date": today,
            "symbol": "AVERAGE",
            "total_count": round(avg_signals_per_etf, 2),
            "signal_0_count": round(avg_signal_0, 2),
            "signal_1_count": round(avg_signal_1, 2),
            "true_up": round(total_true_up / etf_count, 2) if etf_count > 0 else 0,
            "true_down": round(total_true_down / etf_count, 2) if etf_count > 0 else 0,
            "hit_true_up": round(total_hit_true_up / etf_count, 2) if etf_count > 0 else 0,
            "hit_true_down": round(total_hit_true_down / etf_count, 2) if etf_count > 0 else 0
        }])
        all_row = pd.DataFrame([{
            "date": today,
            "symbol": "ALL",
            "total_count": total_signals,
            "signal_0_count": total_signal_0,
            "signal_1_count": total_signal_1,
            "true_up": total_true_up,
            "true_down": total_true_down,
            "hit_true_up": total_hit_true_up,
            "hit_true_down": total_hit_true_down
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
        print(f"[统计] 总市场上涨次数: {total_true_up}")
        print(f"[统计] 总市场下跌次数: {total_true_down}")

        etf_filename = f"etf_signal_detail_h{HORIZON}t{int(THRESHOLD*1000):03d}.csv"
        etf_stat_output = os.path.join(OUTPUT_PATH, etf_filename)
        etf_rows.to_csv(etf_stat_output, index=False)
        print(f"[✓] 每支ETF信号数量写入完成: {etf_stat_output}")

        # 统一仅写入 signal_stat_pretty_h{HORIZON}t{int(THRESHOLD*1000):03d}.txt 文件
        pretty_output_path = os.path.join(OUTPUT_PATH, f"signal_stat_pretty_h{HORIZON}t{int(THRESHOLD*1000):03d}.txt")
        with open(pretty_output_path, "w", encoding="utf-8") as f:
            header = f"{'date':<12} {'symbol':<10} {'total':>8} {'s0':>6} {'s1':>6} {'up':>6} {'dn':>6} {'hit_up':>8} {'hit_dn':>8}"
            f.write(header + "\n")
            f.write("-" * len(header) + "\n")
            for _, row in df_stat.iterrows():
                f.write(f"{row['date']:<12} {row['symbol']:<10} {int(row['total_count']):>8} {int(row['signal_0_count']):>6} {int(row['signal_1_count']):>6} {int(row.get('true_up',0)):>6} {int(row.get('true_down',0)):>6} {int(row.get('hit_true_up',0)):>8} {int(row.get('hit_true_down',0)):>8}\n")
        print(f"[✓] 美观格式写入完成: {pretty_output_path}")
    else:
        print("[!] 无信号统计数据，未生成 CSV")
        print(f"[统计] 被置信度过滤的信号数量: {filtered_signal_total}")

'''
写入实时预测准确率数据到 acc_hXtY.csv 文件。
内容包括：每分钟统计的总准确率、上涨预测准确率、下跌预测准确率和样本总数。
由监控线程累积统计并在程序结束时统一写入。
'''
def _write_accuracy_file():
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

'''
写入预测信号与实际未来走势的对比分析结果。
用于评估每条信号是否命中真实涨跌方向，生成 real_move_analysis_hXtY.csv 文件。
包含 ETF 代码、预测信号、实际 future_return、命中情况等字段。
可用于回测分析、模型表现可解释性研究。
'''
def _write_real_move_analysis():
    if real_move_analysis_records:
        df = pd.DataFrame(real_move_analysis_records)
        df["true_direction"] = df["true_direction"].astype(str)
        outpath = os.path.join(OUTPUT_PATH, f"real_move_analysis_h{HORIZON}t{int(THRESHOLD*1000):03d}.csv")
        df.to_csv(outpath, index=False)
        print(f"[✓] 真实涨跌预测行为分析已保存: {outpath}")


# ===== 写入过滤后信号，与实盘信号一致，补充 ret 和真实方向 =====
def _write_filtered_predict(current_filtered_records):
    """
    写入当前一轮被置信度过滤信号的评估结果，只统计本轮处理的记录。
    参数:
        current_filtered_records: list of dict, 本轮新完成评估的被过滤信号记录，需包含 ret、true_direction 等字段
    """
    global _last_filtered_empty
    if not current_filtered_records:
        # 仅当状态发生变化时输出“无被过滤信号”提示
        if _last_filtered_empty is not True:
            print("[✓] 本轮无被过滤信号评估，无需写入 filtered_predict 文件")
            _last_filtered_empty = True
        return
    _last_filtered_empty = False
    df = pd.DataFrame(current_filtered_records)
    # 直接保留原始字段，不做字段映射
    # 写死字段顺序
    df = df[["timestamp", "symbol", "price", "signal", "ret", "true_direction", "hit"]]
    outpath = os.path.join(OUTPUT_PATH, f"filtered_predict_h{HORIZON}t{int(THRESHOLD*1000):03d}.csv")
    # 覆盖写入文件
    df.to_csv(outpath, index=False)
    print(f"[✓] 过滤后信号写入完成: {outpath}")
    # ==== 新增：统计被过滤信号中后续实际涨跌的情况 ====
    up_count = (df["true_direction"] == "1").sum()
    down_count = (df["true_direction"] == "0").sum()
    neutral_count = (df["true_direction"] == "neutral").sum()
    print(f"[统计] 被过滤信号中上涨: {up_count}，下跌: {down_count}，震荡: {neutral_count}")
    # ==== 新增：统计被过滤信号中 ret 为 NaN 与非 NaN 的数量 ====
    total_filtered = len(df)
    valid_ret_count = df["ret"].notna().sum()
    invalid_ret_count = df["ret"].isna().sum()
    print(f"[统计] 被过滤信号中 ret 可评估: {valid_ret_count}，不可评估: {invalid_ret_count}，总计: {total_filtered}")

# submit_order_to_file 保持原地
def submit_order_to_file(symbol: str, price: float, signal: int, prob: float = 0.5):
    """
    将交易信号写入中间文件供 TORA 实盘交易使用
    美观对齐输出，文件头自动添加
    """
    # mid_price 校验
    if price <= 0:
        return  # 跳过异常价格
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"{now:<20} {symbol:<10} {price:>8.3f} {signal:>3} {prob:>6.2f}\n"
    signal_path = os.path.join(OUTPUT_PATH, f"trade_signal_h{HORIZON}t{int(THRESHOLD*1000):03d}.txt")
    with signal_file_lock:
        is_new_file = not os.path.exists(signal_path)
        with open(signal_path, "a") as f:
            if is_new_file:
                header = f"{'timestamp':<20} {'symbol':<10} {'price':>8} {'sig':>3} {'prob':>6}\n"
                f.write(header)
                f.write("-" * len(header) + "\n")
            f.write(line)


def predict_etf(now_time, sec_id, mid_price, signal, horizon):
    """
    实盘环境下的ETF信号预测与延迟评估
    now_time: 当前时间 (datetime)
    sec_id: 证券ID
    mid_price: 当前中间价
    signal: 预测信号 (0/1)
    horizon: 延迟秒数
    """
    # 防止连续重复 mid_price 被重复记录
    if prediction_cache[sec_id] and prediction_cache[sec_id][-1]["mid_price"] == mid_price:
        return  # 若连续 mid_price 相同，则跳过添加，避免重复预测项

    # 缓存当前 mid_price 和预测信号
    prediction_cache[sec_id].append({
        "timestamp": now_time,
        "mid_price": mid_price,
        "signal": signal,
    })

    # 清理超期数据（保留30秒内）
    threshold_time = pd.to_datetime(now_time) - pd.Timedelta(seconds=horizon + 5)
    prediction_cache[sec_id] = deque([entry for entry in prediction_cache[sec_id] if pd.to_datetime(entry["timestamp"]) >= threshold_time], maxlen=30)
    # 保留原有信号过滤日志输出，但不再即时评估未来涨跌或方向
    # 所有评估操作均延后到 pending_evaluation_queue 处理


# ===== 推理线程：将 snapshot 数据转为信号并记录 =====
def prediction_loop():
    global pending_evaluation_queue
    global filtered_pending_queue
    global filtered_signal_count, filtered_signal_total
    global last_summary_time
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
    last_predict_time = None
    # 新增: 信号冷却记录字典
    signal_cooldown = {}  # key = symbol, value = (last_signal_time, last_signal_direction)
    config_filter_logged = False  # 仅首次输出 config filter 日志
    while True:
        while not snapshot_queue.empty():
            snap = snapshot_queue.get()
            # 注释避开特征值刷屏
            # if DEBUG_MODE:
            #     print("[DEBUG] snapshot keys:", list(snap.keys()))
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
                df["timestamp_sec"] = df["DataTimeStamp"].dt.floor("S")
                df = df.sort_values(["SecurityID", "timestamp_sec"])
                df = df.groupby(["SecurityID", "timestamp_sec"]).first().reset_index()

                df = preprocess_data(df)
                df = add_base_features_etf(df)
                df = add_rolling_features_etf(df)
                # 放大关键低波动特征值，增强模型实盘可预测性
                scale_feats = ["mid_price_std_5", "mid_return_std_5", "mid_price_max_5", "price_return_std_5", "local_max"]
                for feat in scale_feats:
                    if feat in df.columns:
                        df[feat] *= 100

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
                # 在模型预测后，插入 predicted_signal 列
                df["signal"] = y_pred
                df["predicted_signal"] = df["signal"]

                # ===== 新增：保存完整 predict_debug 特征文件，用于后续回测对比 =====
                predict_debug_df = df.copy()
                predict_debug_df["predicted"] = y_pred
                if "DataTimeStamp" in meta.columns:
                    predict_debug_df["DataTimeStamp"] = meta["DataTimeStamp"]
                predict_debug_path = os.path.join(OUTPUT_PATH, f"predict_debug_h{HORIZON}t{int(THRESHOLD*1000):03d}.csv")
                predict_debug_df.to_csv(predict_debug_path, mode="a", index=False, encoding="utf-8-sig")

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

                # ====== 新增去重逻辑：每个 symbol 每秒只保留置信度最高的一条 ======
                df["timestamp_sec"] = pd.to_datetime(df["DataTimeStamp"]).dt.floor("S")
                df = df.sort_values(by=["SecurityID", "timestamp_sec", "signal_proba"], ascending=[True, True, False])
                df = df.drop_duplicates(subset=["SecurityID", "timestamp_sec"])

                # ==== 预测准确率统计逻辑 ====

                for i in range(len(df)):
                    prob = df.loc[i, "signal_proba"]
                    # 新置信度过滤逻辑：低于0.3直接忽略
                    if prob < CONF_FILTER:
                        log(f"[FILTER-STRONG] {df.loc[i, 'SecurityID']} 信号置信度 {prob:.4f} 低于最低门槛 {CONF_FILTER}，已忽略", level="DEBUG")
                        filtered_signal_count += 1
                        filtered_signal_total += 1
                        # === 新增: 低置信度信号延迟评估队列 ===
                        global filtered_pending_queue
                        symbol = df.loc[i, "SecurityID"]
                        now_time = pd.to_datetime(df.loc[i, "DataTimeStamp"])
                        mid_price = df.loc[i, "mid"]
                        predicted_signal = int(df.loc[i, "signal"])
                        filtered_pending_queue.append({
                            "symbol": symbol,
                            "now_time": now_time,
                            "now_mid": mid_price,
                            "prob": prob,
                            "predicted": predicted_signal
                        })
                        continue

                    # groupby("SecurityID") 操作前确保 SecurityID 在列中
                    if "SecurityID" not in df.columns:
                        df = df.reset_index()  # 确保从索引还原回来

                    # 新增: 信号冷却时间判断
                    cooldown_interval = 30  # 冷却秒数
                    symbol = df.loc[i, "SecurityID"]
                    sig = int(df.loc[i, "signal"])
                    now_ts = pd.to_datetime(df.loc[i, "DataTimeStamp"])
                    global cooldown_log_time
                    last_ts, last_dir = signal_cooldown.get(symbol, (None, None))
                    if last_ts and last_dir == sig and (now_ts - last_ts).total_seconds() < cooldown_interval:
                        # 仅每分钟输出一次冷却提示
                        now_minute = now_ts.replace(second=0, microsecond=0)
                        last_log = cooldown_log_time.get(symbol)
                        if last_log is None or (now_minute - last_log).total_seconds() >= 60:
                            log(f"[COOLDOWN] {symbol} 同方向信号冷却中（间隔未达 {cooldown_interval}s），忽略", level="DEBUG")
                            cooldown_log_time[symbol] = now_minute
                        continue
                    signal_cooldown[symbol] = (now_ts, sig)

                    sid = df.loc[i, "SecurityID"]
                    now_time = df.loc[i, "DataTimeStamp"]
                    mid_price = df.loc[i, "mid"]
                    signal = int(df.loc[i, "signal"])
                    prob_val = df.loc[i, "signal_proba"]
                    symbol = sid
                    price = mid_price

                    # 新增: 写入简版 filtered_predict_hXtY.csv（仅含timestamp, symbol, price, signal, signal_proba）
                    filtered_predict_path = os.path.join(OUTPUT_PATH, f"filtered_predict_h{HORIZON}t{int(THRESHOLD*1000):03d}.csv")
                    filtered_row = {
                        "timestamp": pd.to_datetime(now_time).strftime("%Y-%m-%d %H:%M:%S"),
                        "symbol": symbol,
                        "price": price,
                        "signal": signal,
                        "signal_proba": prob_val
                    }
                    if not os.path.exists(filtered_predict_path):
                        pd.DataFrame([filtered_row]).to_csv(filtered_predict_path, index=False)
                    else:
                        pd.DataFrame([filtered_row]).to_csv(filtered_predict_path, mode='a', header=False, index=False)

                    # 预测范围由 config 控制，不再进行二次过滤
                    if not config_filter_logged:
                        log(f"[INFO] 预测范围由 config 控制，不再进行二次过滤", level="DEBUG")
                        config_filter_logged = True

                    # ==== 新增: 追加信号到 pending_evaluation_queue ====
                    snapshot_time = pd.to_datetime(now_time)
                    snapshot_mid = mid_price
                    predicted_signal = signal
                    predicted_prob = prob_val
                    pending_evaluation_queue.append({
                        "symbol": symbol,
                        "now_time": snapshot_time,
                        "now_mid": snapshot_mid,
                        "signal": predicted_signal,
                        "prob": predicted_prob
                    })

                    # === 实盘交易信号写入中间文件（延迟控制在毫秒级）===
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
        # ==== 每分钟实时输出当前轮被过滤信号的统计 ====
        # 收集本轮新完成的被过滤信号记录
        # 筛选出本轮刚刚完成评估的 filtered_pending_queue 记录（即本轮新处理的）
        # 为此，需追踪本轮处理的 filtered_pending_queue 评估结果
        current_filtered_records = []
        # 由于 filtered_pending_queue 处理发生在 prediction_loop 内部循环前面
        # 可通过维护一个本地变量 last_filtered_records_len
        # 但更简单做法是，在处理 filtered_pending_queue 时，收集当前轮新评估的记录
        # 因此，将 filtered_pending_queue 处理部分的每次 append 记录到一个本地变量
        # 这里直接读取上一轮循环中已保存的变量
        if hasattr(prediction_loop, "_last_filtered_records"):
            current_filtered_records = prediction_loop._last_filtered_records
        else:
            current_filtered_records = []
        _write_filtered_predict(current_filtered_records)
        # 清空本轮 filtered 记录缓存
        prediction_loop._last_filtered_records = []

        # 定时输出信号统计摘要
        if time.time() - last_summary_time >= 60:
            print_signal_summary()
            last_summary_time = time.time()
        # ==== 新增: 处理所有待评估信号 ====
        # 定义当前时间戳函数
        def current_timestamp():
            return pd.Timestamp.now()
        now_ts = current_timestamp()
        # 为安全遍历，构造新列表，避免在遍历时修改原队列
        new_pending_evaluation_queue = []
        for signal in list(pending_evaluation_queue):
            # 检查是否达到评估 horizon
            if now_ts - signal["now_time"] >= pd.Timedelta(seconds=HORIZON):
                # 查找对应 symbol 的 future_mid，只匹配同 SecurityID 的 future_list
                future_list = future_snapshots_map.get(signal["symbol"], [])
                # 保证 future_list 只包含当前 symbol 的快照
                matched = [x for x in list(future_list)
                           if pd.to_datetime(x.get("DataTimeStamp", x.get("timestamp", x.get("now_time", None)))) >= signal["now_time"] + pd.Timedelta(seconds=HORIZON)]
                if matched:
                    # 兼容不同存储格式
                    future_mid = matched[0].get("mid", matched[0].get("mid_price", None))
                    if future_mid is None or signal["now_mid"] == 0:
                        ret = None
                    else:
                        ret = future_mid / signal["now_mid"] - 1
                    # 判定 true_direction，确保 threshold 变量与模型评估一致且未混淆
                    threshold = THRESHOLD
                    if ret is not None:
                        if ret >= threshold:
                            true_direction = "1"
                        elif ret <= -threshold:
                            true_direction = "0"
                        else:
                            true_direction = "neutral"
                    else:
                        true_direction = "neutral"
                    # 命中判断逻辑与 true_direction 保持一致（>=, <=）
                    hit = (signal["signal"] == 1 and ret is not None and ret >= threshold) or (signal["signal"] == 0 and ret is not None and ret <= -threshold)
                    # 记录结果到 real_move_analysis_records
                    real_move_analysis_records.append({
                        "timestamp": signal["now_time"].strftime("%Y-%m-%d %H:%M:%S"),
                        "SecurityID": signal["symbol"],
                        "true_direction": true_direction,
                        "ret": round(ret, 6) if ret is not None else None,
                        "predicted_signal": signal["signal"],
                        "hit": hit,
                        "mid_price_now": signal["now_mid"],
                        "mid_price_future": future_mid
                    })
                    # 新增：写入评估结果到 real_move_analysis_records 供 filtered_predict/real_move 文件用
                    real_move_analysis_records.append({
                        "symbol": signal["symbol"],
                        "predicted": signal["signal"],
                        "prob": signal["prob"],
                        "ret": ret,
                        "true_direction": (
                            "1" if ret is not None and ret >= threshold else
                            "0" if ret is not None and ret <= -threshold else
                            "neutral"
                        )
                    })
                    # 更新信号命中统计
                    update_signal_count(signal["signal"], hit, signal["symbol"], signal["now_time"].strftime("%Y-%m-%d"))
                else:
                    # 无法匹配 future_mid，视为 NaN
                    real_move_analysis_records.append({
                        "timestamp": signal["now_time"].strftime("%Y-%m-%d %H:%M:%S"),
                        "SecurityID": signal["symbol"],
                        "true_direction": "neutral",
                        "ret": None,
                        "predicted_signal": signal["signal"],
                        "hit": False,
                        "mid_price_now": signal["now_mid"],
                        "mid_price_future": None
                    })
                    # 新增：写入评估结果到 real_move_analysis_records 供 filtered_predict/real_move 文件用
                    real_move_analysis_records.append({
                        "symbol": signal["symbol"],
                        "predicted": signal["signal"],
                        "prob": signal["prob"],
                        "ret": None,
                        "true_direction": "neutral"
                    })
                    # 更新信号命中统计
                    update_signal_count(signal["signal"], False, signal["symbol"], signal["now_time"].strftime("%Y-%m-%d"))
            else:
                new_pending_evaluation_queue.append(signal)
        pending_evaluation_queue = new_pending_evaluation_queue

        # ==== 新增: 处理被置信度过滤的信号 filtered_pending_queue ====
        # global filtered_pending_queue -- already declared at function top
        # 新增：收集本轮新完成评估的被过滤信号记录
        new_filtered_pending_queue = []
        current_filtered_records = []
        for signal in list(filtered_pending_queue):
            if now_ts - signal["now_time"] >= pd.Timedelta(seconds=HORIZON):
                future_list = future_snapshots_map.get(signal["symbol"], [])
                matched = [x for x in list(future_list)
                           if pd.to_datetime(x.get("DataTimeStamp", x.get("timestamp", x.get("now_time", None)))) >= signal["now_time"] + pd.Timedelta(seconds=HORIZON)]
                if matched:
                    future_mid = matched[0].get("mid", matched[0].get("mid_price", None))
                    if future_mid is None or signal.get("now_mid", 0) == 0:
                        ret = None
                    else:
                        ret = future_mid / signal.get("now_mid", 1) - 1
                    threshold = THRESHOLD
                    true_direction = (
                        "1" if ret is not None and ret >= threshold else
                        "0" if ret is not None and ret <= -threshold else
                        "neutral"
                    )
                    record = {
                        "timestamp": signal["now_time"].strftime("%Y-%m-%d %H:%M:%S"),
                        "symbol": signal["symbol"],
                        "price": signal.get("now_mid", None),
                        "signal": signal.get("predicted", signal.get("signal", None)),
                        "ret": ret,
                        "true_direction": true_direction,
                        "hit": None  # 被过滤信号默认不统计 hit
                    }
                    current_filtered_records.append(record)
                    # 仍然写入 real_move_analysis_records 以兼容历史行为
                    real_move_analysis_records.append({
                        "symbol": signal["symbol"],
                        "predicted": signal.get("predicted", signal.get("signal", None)),
                        "prob": signal["prob"],
                        "ret": ret,
                        "true_direction": true_direction
                    })
                # 若找不到 future_mid 则忽略
            else:
                new_filtered_pending_queue.append(signal)
        filtered_pending_queue = new_filtered_pending_queue
        # 缓存本轮新完成评估的被过滤信号记录，供本轮 _write_filtered_predict 调用
        prediction_loop._last_filtered_records = current_filtered_records

        time.sleep(0.2)

# ===== 评估线程：使用 mid price 模拟未来表现并判断预测正确性 =====
def evaluation_loop():
    """
    模型预测评估线程，用于实时记录累计准确率并写入 acc_*.csv 文件。
    启动时延迟 horizon 秒后再开始评估。
    """
    acc_list = []
    # 延迟评估启动
    start_time = time.time()
    while time.time() - start_time < HORIZON:
        time.sleep(1)  # 等待至少 horizon 秒后再开始评估
    # 统一 acc 文件命名，确保与 rtmv2.py 兼容
    # === 修改 threshold_str 的生成逻辑 ===
    threshold = THRESHOLD
    if "." in str(threshold):
        threshold_str = str(threshold).split(".")[1]
    else:
        threshold_str = str(int(threshold))
    acc_filename = f"acc_h{HORIZON}t{threshold_str}.csv"
    acc_path = os.path.join(OUTPUT_PATH, acc_filename)
    print(f"[✓] 启动评估写入: {acc_path}")

    while True:
        time.sleep(60)  # 每分钟评估一次

        # 统计命中数据
        total_up = 0
        hit_up = 0
        total_down = 0
        hit_down = 0
        true_up = 0
        hit_true_up = 0
        true_down = 0
        hit_true_down = 0

        for key in signal_count:
            stat = signal_count[key]
            # stat[1] 为 signal=1 总数，stat['hit_1'] 命中数
            if stat[1] > 0:
                total_up += stat[1]
                hit_up += stat.get('hit_1', 0)
            if stat[0] > 0:
                total_down += stat[0]
                hit_down += stat.get('hit_0', 0)
            # 汇总真实涨跌方向和命中
            true_up += stat.get("true_up", 0)
            hit_true_up += stat.get("hit_true_up", 0)
            true_down += stat.get("true_down", 0)
            hit_true_down += stat.get("hit_true_down", 0)

        total_count = total_up + total_down
        total_hit = hit_up + hit_down

        if total_count == 0:
            acc = 0.0
            up_acc = 0.0
            down_acc = 0.0
        else:
            acc = round(total_hit / total_count, 4)
            up_acc = round(hit_up / total_up, 4) if total_up > 0 else 0.0
            down_acc = round(hit_down / total_down, 4) if total_down > 0 else 0.0

        acc_list.append({
            "time": datetime.now().strftime("%H:%M:%S"),
            "acc": acc,
            "up_acc": up_acc,
            "down_acc": down_acc,
            "hit_up": hit_up,
            "total_up": total_up,
            "hit_down": hit_down,
            "total_down": total_down,
            "true_up": true_up,
            "true_down": true_down,
            "hit_true_up": hit_true_up,
            "hit_true_down": hit_true_down
        })

        df_acc = pd.DataFrame(acc_list)
        df_acc.to_csv(acc_path, index=False)
        print(f"[✓] 写入模型准确率文件: {acc_path}")

        if DEBUG_MODE:
            print(f"[EVAL] acc: {acc} | up_acc: {up_acc} | down_acc: {down_acc} | total: {total_count}")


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
            self.api.SubscribeTransaction(SZ_Securities, lev2mdapi.TORA_TSTP_EXD_SZSE)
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
        # 非交易时段（09:30-15:00）不处理行情
        now_time = datetime.now().time()
        if now_time < datetime.strptime("09:30", "%H:%M").time() or now_time > datetime.strptime("15:00", "%H:%M").time():
            return  # 非交易时段不处理行情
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

        # ===== 主动统计真实市场涨跌方向 =====
        now_dt = now
        sec_id = symbol
        key = (now_dt.strftime("%Y-%m-%d"), sec_id)
        if key not in signal_count:
            signal_count[key] = {
                "total": 0, 0: 0, 1: 0, "hit_0": 0, "hit_1": 0,
                "true_up": 0, "true_down": 0,
                "hit_true_up": 0, "hit_true_down": 0
            }

        # 在满足 horizon 的数据后，计算 return
        future_data = future_snapshots_map[sec_id]
        if len(future_data) >= HORIZON + 1:
            # ====== 去重统计逻辑 ======
            # 避免因行情高频触发，导致对同一个 symbol 在 horizon 内重复统计上涨/下跌次数
            last_time = last_analysis_time.get(sec_id)
            if last_time is not None and (now - last_time).total_seconds() < HORIZON:
                return
            last_analysis_time[sec_id] = now
            now_mid = future_data[0]["mid"]
            future_mid = future_data[HORIZON]["mid"]
            if now_mid > 0:
                ret = (future_mid - now_mid) / now_mid
                if ret > THRESHOLD:
                    signal_count[key]["true_up"] += 1
                elif ret < -THRESHOLD:
                    signal_count[key]["true_down"] += 1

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
        # 延迟导入 traderapi 及 TraderSpi，仅在启用交易时导入
        from trader_api import traderapi
        from trader_api.tora_trader_sim import TraderSpi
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
