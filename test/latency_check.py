#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# latency_check.py - 基于 TORA 实时行情延迟监控脚本

import sys
import os
import time
from datetime import datetime

# ===== 设置根目录以便正确导入模块 =====
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "."))
sys.path.append(ROOT_DIR)

# ===== 项目内部模块导入 =====
from data_loader import lev2mdapi
from config import SH_Securities, SZ_Securities, LOCAL_IF_ADDRESS, MULTICAST_ADDRESS

# ===== 延迟阈值（秒） =====
LATENCY_THRESHOLD = 1.5


def check_latency(snapshot):
    try:
        market_time_str = snapshot.get("DataTimeStamp", "")
        market_time = datetime.strptime(market_time_str, "%Y-%m-%d %H:%M:%S")
        local_time = datetime.now()
        latency = (local_time - market_time).total_seconds()

        if abs(latency) > LATENCY_THRESHOLD:
            print(f"[延迟告警] 延迟: {latency:.3f}s | 行情时间: {market_time_str} | 当前时间: {local_time.strftime('%H:%M:%S')}")
        else:
            print(f"[正常] 延迟: {latency:.3f}s")
    except Exception as e:
        print(f"[解析错误] {e}")


# ===== SPI类定义 =====
class LatencyCheckSpi(lev2mdapi.CTORATstpLev2MdSpi):
    def __init__(self, api):
        super().__init__()
        self.api = api

    def OnFrontConnected(self):
        print("[连接成功] 已连接行情服务器，开始登录")
        login = lev2mdapi.CTORATstpReqUserLoginField()
        self.api.ReqUserLogin(login, 1)

    def OnRspUserLogin(self, p1, p2, *_):
        if p2['ErrorID'] == 0:
            print("[登录成功] 开始订阅行情")
            self.api.SubscribeMarketData(SH_Securities, lev2mdapi.TORA_TSTP_EXD_SSE)
            self.api.SubscribeMarketData(SZ_Securities, lev2mdapi.TORA_TSTP_EXD_SZSE)
        else:
            print(f"[登录失败] {p2['ErrorMsg']}")

    def OnRtnMarketData(self, p, *_):
        snapshot = {
            "DataTimeStamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "SecurityID": p.get("SecurityID", b"UNKNOWN").decode() if isinstance(p.get("SecurityID", b"UNKNOWN"), bytes) else p.get("SecurityID", "UNKNOWN"),
            "LastPrice": p.get("LastPrice", 0)
        }
        check_latency(snapshot)


# ===== 主程序入口 =====
if __name__ == "__main__":
    print("=== 启动 TORA 实时行情延迟检测 ===")
    print("TORA API Version:", lev2mdapi.CTORATstpLev2MdApi_GetApiVersion())

    api = lev2mdapi.CTORATstpLev2MdApi_CreateTstpLev2MdApi(lev2mdapi.TORA_TSTP_MST_MCAST, True)
    spi = LatencyCheckSpi(api)
    api.RegisterSpi(spi)
    api.RegisterMulticast(MULTICAST_ADDRESS, LOCAL_IF_ADDRESS, "")
    api.Init()

    input("\n>>> 按回车退出程序...\n")
