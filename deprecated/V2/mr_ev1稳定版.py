#!/usr/bin/python
# -*- coding: UTF-8 -*-
# mr_ev1.py — 实盘预测 + 时间实时评估 (适配二分类)

import re
import sys
import os
import time
import threading
import pandas as pd
from datetime import datetime
from queue import Queue
from collections import deque
import joblib
import numpy as np

from data_loader import lev2mdapi
from deprecated.preprocess_old import preprocess_data
from feature_engineering.base_features_etf import add_base_features_etf
from feature_engineering.rolling_features_etf import add_rolling_features_etf
from model.predict_etf import predict_signal_etf

# ===== 环境设置 =====
IS_SERVER = input("是否为服务器环境？(y/n)：").strip().lower() == 'y'
ROOT_PATH = "/data1" if IS_SERVER else os.path.abspath("../..")
OUTPUT_PATH = os.path.join(ROOT_PATH, "output")
os.makedirs(OUTPUT_PATH, exist_ok=True)

# ===== 展示 output 下的所有模型文件并支持自动提取 horizon/threshold =====
print("\n当前 output 目录下可用模型文件：")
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
        print(f" {i}. {fname}  (h={h}, t={t})")

if not model_map:
    print("未找到可用模型文件，程序终止")
    sys.exit(1)

# ===== 选择模型并自动设置参数 =====
selection = input("请输入要使用的模型编号：").strip()
if selection not in model_map:
    print("无效选择")
    sys.exit(1)

selected = model_map[selection]
model_filename = selected["filename"]
HORIZON = selected["h"]
THRESHOLD = selected["t"]
model_id = f"h{HORIZON}t{str(THRESHOLD).replace('.', '')}"
MODEL_PATH = os.path.join(OUTPUT_PATH, model_filename)

print(f"\n[✓] 选择模型文件: {model_filename}")
print(f"[✓] 自动配置 HORIZON={HORIZON}, THRESHOLD={THRESHOLD}")


# # ===== 手动输入参数 =====
# HORIZON = int(input("\n请输入 HORIZON（整数，例如 5）：").strip())
# THRESHOLD = float(input("请输入 THRESHOLD（浮点数，例如 0.0001）：").strip())

# ===== 命名逻辑：h5t001 / h5t0015 =====
# t_str = str(THRESHOLD).replace('.', '')
# default_model_filename = f"model_best_{model_id}.pkl"
# model_filename = input(f"请输入模型文件名（默认 {default_model_filename}）: ").strip() or default_model_filename
# MODEL_PATH = os.path.join(OUTPUT_PATH, model_filename)

# 延迟导入 config（避免一开始打断输入流程）
from config import SH_Securities, SZ_Securities, LOCAL_IF_ADDRESS, MULTICAST_ADDRESS

# ===== 路径定义 =====
predict_file = os.path.join(OUTPUT_PATH, f"predict_{model_id}.csv")
debug_file = os.path.join(OUTPUT_PATH, f"predict_debug_{model_id}.csv")
eval_file = os.path.join(OUTPUT_PATH, f"eval_{model_id}.csv")
acc_file = os.path.join(OUTPUT_PATH, f"acc_{model_id}.csv")

# ===== 模型加载 =====
model = joblib.load(MODEL_PATH)
FEATURE_LIST = model.get_booster().feature_names if hasattr(model, "get_booster") else model.feature_name_

# ===== 初始化数据结构 =====
snapshot_queue = Queue()
future_snapshots = deque(maxlen=5000)
total_eval_count, correct_eval_count = 0, 0
pred_list, true_list = [], []

# ===== 推理线程 =====
def prediction_loop():
    buffer = []
    snapshot_counter = 0
    last_time = time.time()

    while True:
        while not snapshot_queue.empty():
            buffer.append(snapshot_queue.get())
            snapshot_counter += 1

        if len(buffer) >= 10:
            try:
                df = pd.DataFrame(buffer)
                df = preprocess_data(df)
                df = add_base_features_etf(df)
                df = add_rolling_features_etf(df)

                if 'BidPx1' not in df.columns and 'BidPrice1' in df.columns:
                    df['BidPx1'] = df['BidPrice1']
                if 'AskPx1' not in df.columns and 'AskPrice1' in df.columns:
                    df['AskPx1'] = df['AskPrice1']

                for feat in FEATURE_LIST:
                    if feat not in df.columns:
                        df[feat] = 0

                df = df.replace([float('inf'), -float('inf')], pd.NA).fillna(0)
                if df.empty:
                    buffer.clear()
                    continue

                meta = df[['DataTimeStamp', 'SecurityID', 'LastPrice']].copy()
                df_model = df[FEATURE_LIST]

                pred = predict_signal_etf(df_model, model=model, features=FEATURE_LIST)
                pred['DataTimeStamp'] = meta['DataTimeStamp']
                pred['SecurityID'] = meta['SecurityID']
                pred['mid_price'] = np.where(meta['LastPrice'] > 0, meta['LastPrice'], df.get('BidPx1', 0))
                pred['mid'] = pred['mid_price']

                pred[['DataTimeStamp', 'SecurityID', 'mid_price', 'signal']].to_csv(
                    predict_file, mode='a', index=False, header=not os.path.exists(predict_file),
                    columns=["DataTimeStamp", "SecurityID", "mid_price", "signal"]
                )

                debug_df = df.copy()
                debug_df['DataTimeStamp'] = meta['DataTimeStamp']
                debug_df['SecurityID'] = meta['SecurityID']
                debug_df['signal'] = pred['signal'].values
                debug_df['mid'] = pred['mid'].values

                debug_df.to_csv(debug_file, mode='a', index=False, header=not os.path.exists(debug_file))

                for i in range(len(pred)):
                    future_snapshots.append({
                        "DataTimeStamp": pred.loc[i, "DataTimeStamp"],
                        "SecurityID": pred.loc[i, "SecurityID"],
                        "mid": pred.loc[i, "mid"],
                        "signal": pred.loc[i, "signal"]
                    })

                buffer.clear()
            except Exception as e:
                print(f"[推理错误] {e}")
                buffer.clear()

        if time.time() - last_time > 60:
            print(f"[监控] snapshot数量/分钟: {snapshot_counter}")
            snapshot_counter = 0
            last_time = time.time()

        time.sleep(0.2)

# ===== 评估线程 =====
def evaluation_loop():
    global total_eval_count, correct_eval_count
    snapshot_dict = {}

    while True:
        if future_snapshots:
            try:
                row = future_snapshots[-1]
                sid = row['SecurityID']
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

                    if abs(delta) < THRESHOLD:
                        continue

                    true_label = 1 if delta > 0 else 0
                    pred_label = int(now['signal'])

                    success = int(pred_label == true_label)
                    total_eval_count += 1
                    correct_eval_count += success
                    pred_list.append(pred_label)
                    true_list.append(true_label)

                    df_stat = pd.DataFrame({'pred': pred_list, 'true': true_list})
                    acc = (df_stat['pred'] == df_stat['true']).mean()
                    up_acc = (df_stat[df_stat['true'] == 1]['pred'] == df_stat[df_stat['true'] == 1]['true']).mean() if not df_stat[df_stat['true'] == 1].empty else 0
                    down_acc = (df_stat[df_stat['true'] == 0]['pred'] == df_stat[df_stat['true'] == 0]['true']).mean() if not df_stat[df_stat['true'] == 0].empty else 0

                    time_str = datetime.now().strftime("%H:%M:%S")
                    print(f"[SUMMARY] {time_str} | 总准确率={acc:.2%} | ↑准确率={up_acc:.2%} | ↓准确率={down_acc:.2%}")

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

# ===== TORA 行情连接 SPI =====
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

# ===== 主程序入口 =====
if __name__ == "__main__":
    print("TORA API Version:", lev2mdapi.CTORATstpLev2MdApi_GetApiVersion())
    api = lev2mdapi.CTORATstpLev2MdApi_CreateTstpLev2MdApi(lev2mdapi.TORA_TSTP_MST_MCAST, True)
    spi = Lev2MdSpi(api)
    api.RegisterSpi(spi)
    api.RegisterMulticast(MULTICAST_ADDRESS, LOCAL_IF_ADDRESS, "")
    api.Init()

    threading.Thread(target=prediction_loop, daemon=True).start()
    threading.Thread(target=evaluation_loop, daemon=True).start()

    input(">>> 按回车退出程序...\n")