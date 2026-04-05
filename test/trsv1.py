#!/usr/bin/python
# -*- coding: UTF-8 -*-
# 接收实时行情测试脚本
import sys
import os
import csv
from datetime import datetime
from collections import defaultdict

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from data_loader import lev2mdapi
from config import SH_Securities, SZ_Securities, LOCAL_IF_ADDRESS, MULTICAST_ADDRESS

# 收到行情的标的记录
received_ids = defaultdict(int)

# 输出路径
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "test_output")
os.makedirs(OUTPUT_DIR, exist_ok=True)
now_str = datetime.now().strftime("%Y%m%d_%H%M%S")
CSV_PATH = os.path.join(OUTPUT_DIR, f"realtime_subscription_stats_{now_str}.csv")

class TestLev2Spi(lev2mdapi.CTORATstpLev2MdSpi):
    def __init__(self, api):
        super().__init__()
        self.api = api

    def OnFrontConnected(self):
        print("[连接成功] 登录中...")
        login_req = lev2mdapi.CTORATstpReqUserLoginField()
        self.api.ReqUserLogin(login_req, 1)

    def OnRspUserLogin(self, pRspUserLogin, pRspInfo, nRequestID, bIsLast):
        if pRspInfo['ErrorID'] == 0:
            print("[登录成功] 开始订阅行情")
            self.api.SubscribeMarketData(SH_Securities, lev2mdapi.TORA_TSTP_EXD_SSE)
            self.api.SubscribeMarketData(SZ_Securities, lev2mdapi.TORA_TSTP_EXD_SZSE)
        else:
            print(f"[登录失败] 错误信息: {pRspInfo['ErrorMsg']}")

    def OnRtnMarketData(self, p, *_):
        sec_id = p.get("SecurityID", b"UNKNOWN")
        if isinstance(sec_id, bytes):
            sec_id = sec_id.decode()
        bid = p.get("BidPrice1", 0)
        ask = p.get("AskPrice1", 0)
        mid = (bid + ask) / 2 if bid > 0 and ask > 0 else 0
        received_ids[sec_id] += 1
        print(f"[行情推送] 时间={datetime.now().strftime('%H:%M:%S')} 标的={sec_id} mid={mid:.4f} bid={bid:.4f} ask={ask:.4f}")

if __name__ == "__main__":
    print(">>> 启动行情接入测试（按 Ctrl+C 停止）")
    print("TORA Version:", lev2mdapi.CTORATstpLev2MdApi_GetApiVersion())

    api = lev2mdapi.CTORATstpLev2MdApi_CreateTstpLev2MdApi(lev2mdapi.TORA_TSTP_MST_MCAST, True)
    spi = TestLev2Spi(api)
    api.RegisterSpi(spi)
    api.RegisterMulticast(MULTICAST_ADDRESS, LOCAL_IF_ADDRESS, "")
    api.Init()

    try:
        while True:
            pass
    except KeyboardInterrupt:
        print("\n>>> 接收到 Ctrl+C，保存行情接入统计结果")
        with open(CSV_PATH, "w", newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(["SecurityID", "Count"])
            for sid, count in sorted(received_ids.items()):
                writer.writerow([sid, count])
                print(f"{sid}: 收到 {count} 次行情")
        print(f"\n>>> 行情统计已保存至：{CSV_PATH}")
