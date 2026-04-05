#!/usr/bin/python
# -*- coding: UTF-8 -*-
# mr_ev1.py — 实盘预测 + 时间实时评估（适配二分类）

#
# 启动时询问是否启用实盘交易（True 表示交易，False 表示仅预测）
spi_trading = None  # 用于交易 SPI

import sys
# ===== 实盘交易启用交互，程序启动时立即询问 =====
if "--no-trade" in sys.argv:
    ENABLE_TRADING = False
else:
    ENABLE_TRADING = input("是否启用实盘交易？输入 y 启用，其他键跳过: ").strip().lower() == 'y'

import os
import sys
import signal
 # 新增: 记录每日每只ETF信号数量及信号分布
signal_count = {}  # key = (date, symbol), value = {"total": int, 0: int, 1: int}
# 新增: 置信度过滤计数
filtered_signal_count = 0
filtered_signal_total = 0

# ===== 信号统计写入函数 =====
def write_signal_stat():
    print("[保存] 写入每日信号统计 CSV...")
    print("[DEBUG] 当前 signal_count 条目数量:", len(signal_count))
    print("[DEBUG] 当前 signal_count 内容预览:")
    for i, ((date, sid), stats) in enumerate(signal_count.items()):
        if i < 10:
            print(f"  {date} | {sid} | {stats}")

    today = datetime.now().strftime("%Y-%m-%d")
    output_path = os.path.join(OUTPUT_PATH, f"signal_stat_{today.replace('-', '')}.csv")

    # 构建 DataFrame，包含 total_count, signal_0_count, signal_1_count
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
        # 汇总统计
        total_signals = df_stat["total_count"].sum()
        total_signal_0 = df_stat["signal_0_count"].sum()
        total_signal_1 = df_stat["signal_1_count"].sum()
        etf_count = len(df_stat)
        avg_signals_per_etf = total_signals / etf_count if etf_count > 0 else 0
        avg_signal_0 = total_signal_0 / etf_count if etf_count > 0 else 0
        avg_signal_1 = total_signal_1 / etf_count if etf_count > 0 else 0

        # 汇总行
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
        # ALL 行与原 ALL 行一致（等价于 total 行）
        all_row = pd.DataFrame([{
            "date": today,
            "symbol": "ALL",
            "total_count": total_signals,
            "signal_0_count": total_signal_0,
            "signal_1_count": total_signal_1
        }])

        # 拼接顺序: TOTAL, AVERAGE, ALL, ETF明细
        df_stat = pd.concat([total_row, average_row, all_row, df_stat], ignore_index=True)

        # 排序: 统计行在前，ETF明细按 total_count 降序
        stat_rows = df_stat[df_stat["symbol"].isin(["ALL", "TOTAL", "AVERAGE"])]
        etf_rows = df_stat[~df_stat["symbol"].isin(["ALL", "TOTAL", "AVERAGE"])]
        etf_rows = etf_rows.sort_values(by="total_count", ascending=False)
        df_stat = pd.concat([stat_rows, etf_rows], ignore_index=True)
        df_stat.to_csv(output_path, index=False)
        print(f"[✓] 写入完成: {output_path}")
        print(f"[统计] 总信号数量: {total_signals}")
        print(f"[统计] 平均每支ETF信号数量: {avg_signals_per_etf:.2f}")
        print(f"[统计] 被置信度过滤的信号数量: {filtered_signal_total}")

        etf_stat = etf_rows
        etf_stat_output = os.path.join(OUTPUT_PATH, f"etf_signal_detail_{today.replace('-', '')}.csv")
        etf_stat.to_csv(etf_stat_output, index=False)
        print(f"[✓] 每支ETF信号数量写入完成: {etf_stat_output}")

        # === 额外输出美观对齐版本 TXT 文件 ===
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
FEATURE_LIST = model.get_booster().feature_names if hasattr(model, "get_booster") else model.feature_name_

# ===== 全局缓存 =====
snapshot_queue = Queue()
future_snapshots_map = {}
total_eval_count = correct_eval_count = 0
pred_list, true_list = [], []

# ===== 推理线程：将 snapshot 数据转为信号并记录 =====
def prediction_loop():
    global filtered_signal_count, filtered_signal_total
    buffer = []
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

    while True:
        while not snapshot_queue.empty():
            buffer.append(snapshot_queue.get())
            snapshot_counter += 1

        # 非交易时段跳过推理（09:30~15:00）
        now_time = datetime.now().time()
        if now_time < datetime.strptime("09:30", "%H:%M").time() or now_time > datetime.strptime("15:00", "%H:%M").time():
            buffer.clear()
            time.sleep(0.2)
            continue

        if len(buffer) >= 10:
            try:
                df = pd.DataFrame(buffer)
                df = preprocess_data(df)
                df = add_base_features_etf(df)
                df = add_rolling_features_etf(df)

                # 补充部分缺失字段
                if 'BidPx1' not in df.columns and 'BidPrice1' in df.columns:
                    df['BidPx1'] = df['BidPrice1']
                if 'AskPx1' not in df.columns and 'AskPrice1' in df.columns:
                    df['AskPx1'] = df['AskPrice1']

                # 缺失特征统一补零
                for feat in FEATURE_LIST:
                    if feat not in df.columns:
                        df[feat] = 0

                df = df.replace([float('inf'), -float('inf')], pd.NA).fillna(0)
                if df.empty:
                    buffer.clear()
                    continue

                meta = df[['DataTimeStamp', 'SecurityID', 'LastPrice']].copy()
                df_model = df[FEATURE_LIST]

                # 模型预测（增加 signal_proba 字段）
                pred = predict_signal_etf(df_model, model=model, features=FEATURE_LIST)
                if hasattr(model, "predict_proba"):
                    prob = model.predict_proba(df_model)[:, 1]
                    pred['signal_proba'] = prob
                else:
                    pred['signal_proba'] = 0.5  # 无 predict_proba 情况下默认
                pred['DataTimeStamp'] = meta['DataTimeStamp']
                pred['SecurityID'] = meta['SecurityID']
                # 优先使用 BidPx1，其次 LastPrice
                pred['mid_price'] = np.where(df.get('BidPx1', 0) > 0, df.get('BidPx1', 0), meta['LastPrice'])
                pred['mid'] = pred['mid_price']

                # 保存预测结果和 debug 数据
                pred[['DataTimeStamp', 'SecurityID', 'mid_price', 'signal']].to_csv(
                    predict_file, mode='a', index=False, header=not os.path.exists(predict_file))

                debug_df = df.copy()
                debug_df['DataTimeStamp'] = meta['DataTimeStamp']
                debug_df['SecurityID'] = meta['SecurityID']
                debug_df['signal'] = pred['signal'].values
                debug_df['mid'] = pred['mid'].values
                debug_df.to_csv(debug_file, mode='a', index=False, header=not os.path.exists(debug_file))

                # 写入缓存用于后续评估 & 实盘下单
                for i in range(len(pred)):
                    prob = pred.loc[i, "signal_proba"]
                    # 弱信号过滤逻辑
                    if abs(prob - 0.5) < 0.1:
                        filtered_signal_count += 1
                        filtered_signal_total += 1
                        continue  # 弱信号，跳过下单与统计

                    sid = pred.loc[i, "SecurityID"]
                    if sid not in future_snapshots_map:
                        from collections import deque
                        future_snapshots_map[sid] = deque(maxlen=HORIZON + 5)
                    future_snapshots_map[sid].append({
                        "DataTimeStamp": pred.loc[i, "DataTimeStamp"],
                        "SecurityID": sid,
                        "mid": pred.loc[i, "mid"],
                        "signal": pred.loc[i, "signal"]
                    })

                    # 新增: 统计每日每只ETF信号数量和信号分布
                    date_str = pred.loc[i, "DataTimeStamp"][:10]
                    signal_val = int(pred.loc[i, "signal"])
                    key = (date_str, sid)
                    if key not in signal_count:
                        signal_count[key] = {"total": 0, 0: 0, 1: 0}
                    signal_count[key]["total"] += 1
                    if signal_val in [0, 1]:
                        signal_count[key][signal_val] += 1

                    # === 实盘交易信号写入中间文件（延迟控制在毫秒级）===
                    signal = pred.loc[i, "signal"]
                    symbol = sid
                    price = pred.loc[i, "mid"]
                    prob_val = pred.loc[i, "signal_proba"]
                    if signal in [0, 1]:
                        submit_order_to_file(symbol=symbol, price=price, signal=signal, prob=prob_val)

                # ==== 每分钟输出一次推理信号总数 ====
                total_predict_count += len(pred)
                if time.time() - last_predict_log_time > 60:
                    print(f"[ETF][PREDICT] 最近一分钟预测信号数量：{total_predict_count} 条")
                    total_predict_count = 0
                    last_predict_log_time = time.time()

                # === signal=1/0 分布累计统计（节流打印） ===
                n1 = (pred['signal'] == 1).sum()
                n0 = (pred['signal'] == 0).sum()
                signal_1_total += n1
                signal_0_total += n0
                pred_counter += len(pred)
                buffer.clear()
            except Exception as e:
                print(f"[推理错误] {e}")
                buffer.clear()

        # 每分钟输出监控信息
        if time.time() - last_time > 60:
            print(f"[监控] snapshot数量/分钟: {snapshot_counter}")
            snapshot_counter = 0
            last_time = time.time()
            # ==== 每分钟节奏输出 signal 统计 ====
            print(f"[PREDICT] 最近一分钟共预测 {pred_counter} 条，signal=1: {signal_1_total}，signal=0: {signal_0_total}，被过滤: {filtered_signal_count}")
            pred_counter = 0
            signal_1_total = 0
            signal_0_total = 0
            filtered_signal_count = 0

        time.sleep(0.2)

# ===== 评估线程：使用 mid price 模拟未来表现并判断预测正确性 =====
def evaluation_loop():
    global total_eval_count, correct_eval_count
    snapshot_dict = {}
    # 新增: 跳过评估计数器和时间
    skipped_eval_count = 0
    last_eval_log_time = time.time()
    # 新增: 控制 delta=0 输出频率
    last_zero_delta_log_time = 0

    while True:
        for sid, queue in future_snapshots_map.items():
            if not queue:
                continue
            try:
                row = queue[-1]
                now_time = row['DataTimeStamp']

                if sid not in snapshot_dict:
                    snapshot_dict[sid] = deque(maxlen=HORIZON + 2)
                snapshot_dict[sid].append(row)

                if len(snapshot_dict[sid]) >= HORIZON + 1:
                    hist = list(snapshot_dict[sid])
                    now = hist[-HORIZON - 1]
                    future_price = hist[-1]['mid']
                    now_price = now['mid']
                    delta = future_price - now_price

                    # 严格等于 0 时输出调试信息（每分钟最多一次）
                    if abs(delta) < 1e-9:
                        now_ts = time.time()
                        if now_ts - last_zero_delta_log_time > 60:
                            print(f"[调试] {sid} now={now_price} future={future_price} Δ=0.00000 now_t={now['DataTimeStamp']} future_t={hist[-1]['DataTimeStamp']}")
                            last_zero_delta_log_time = now_ts

                    # 涨跌幅不明显则忽略
                    if abs(delta) < THRESHOLD:
                        # print(f"[跳过评估] {sid} 波动 Δ={delta:.5f} < 阈值 {THRESHOLD:.5f}")
                        skipped_eval_count += 1
                        continue

                    true_label = 1 if delta > 0 else 0
                    pred_label = int(now['signal'])

                    success = int(pred_label == true_label)
                    total_eval_count += 1
                    correct_eval_count += success
                    pred_list.append(pred_label)
                    true_list.append(true_label)

                    # 统计精度
                    df_stat = pd.DataFrame({'pred': pred_list, 'true': true_list})
                    acc = (df_stat['pred'] == df_stat['true']).mean()
                    up_acc = (df_stat[df_stat['true'] == 1]['pred'] == df_stat[df_stat['true'] == 1]['true']).mean() if not df_stat[df_stat['true'] == 1].empty else 0
                    down_acc = (df_stat[df_stat['true'] == 0]['pred'] == df_stat[df_stat['true'] == 0]['true']).mean() if not df_stat[df_stat['true'] == 0].empty else 0

                    time_str = datetime.now().strftime("%H:%M:%S")
                    print(f"[SUMMARY] {time_str} | 总准确率={acc:.2%} | ↑准确率={up_acc:.2%} | ↓准确率={down_acc:.2%}")

                    # 每分钟输出统计跳过评估数量
                    if time.time() - last_eval_log_time > 60:
                        print(f"[EVAL] 最近一分钟跳过评估 {skipped_eval_count} 条（Δ<阈值）")
                        skipped_eval_count = 0
                        last_eval_log_time = time.time()

                    # 写入日志
                    with open(eval_file, "a") as f:
                        if f.tell() == 0:
                            f.write("DataTimeStamp,SecurityID,pred,true,success,acc\n")
                        f.write(f"{now_time},{sid},{pred_label},{true_label},{success},{acc:.4f}\n")

                    with open(acc_file, "a") as f:
                        if f.tell() == 0:
                            f.write("Time,acc,up_acc,down_acc\n")
                        f.write(f"{time_str},{acc:.4f},{up_acc:.4f},{down_acc:.4f}\n")

            except Exception as e:
                print(f"[评估错误] {e}")
        time.sleep(0.2)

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
        snapshot = {
            "DataTimeStamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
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
        snapshot_queue.put(snapshot)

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

    def handle_exit(sig, frame):
        print("\n[退出] 捕获到中断信号，正在保存信号统计数据...")
        write_signal_stat()
        sys.exit(0)

    # 新增: 手动回车退出线程
    def input_exit_watch():
        input("[手动退出] 按 Enter 键保存信号并退出...\n")
        print("[退出] 接收到手动回车，正在保存信号统计...")
        write_signal_stat()
        sys.exit(0)

    signal.signal(signal.SIGINT, handle_exit)

    threading.Thread(target=prediction_loop, daemon=True).start()
    threading.Thread(target=evaluation_loop, daemon=True).start()
    threading.Thread(target=input_exit_watch, daemon=True).start()

    # 主线程循环，自动退出逻辑
    while True:
        time.sleep(0.2)
        # 自动退出逻辑：收盘后退出
        if datetime.now().time() > datetime.strptime("15:01", "%H:%M").time():
            print("[自动退出] 已过收盘时间，保存并退出")
            write_signal_stat()
            sys.exit(0)