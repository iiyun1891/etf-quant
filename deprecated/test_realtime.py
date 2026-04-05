# test_tora_marketdata.py
import os
import sys
import time
from datetime import datetime
from config import SH_Securities, SZ_Securities, LOCAL_IF_ADDRESS, MULTICAST_ADDRESS

# 添加项目路径
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "data_loader")))
import lev2mdapi

class MarketDataSpi(lev2mdapi.CTORATstpLev2MdSpi):
    def __init__(self, api):
        super().__init__()
        self.api = api

    def OnFrontConnected(self):
        print("[连接成功] 正在登录...")
        login = lev2mdapi.CTORATstpReqUserLoginField()
        self.api.ReqUserLogin(login, 1)

    def OnRspUserLogin(self, p1, p2, *_):
        if p2['ErrorID'] == 0:
            print("[登录成功] 开始订阅行情数据...")
            self.api.SubscribeMarketData(SH_Securities, lev2mdapi.TORA_TSTP_EXD_SSE)
            self.api.SubscribeMarketData(SZ_Securities, lev2mdapi.TORA_TSTP_EXD_SZSE)
        else:
            print(f"[登录失败] ErrorID={p2['ErrorID']} Msg={p2['ErrorMsg']}")

    def OnRtnMarketData(self, p, *_):
        code = p.get("SecurityID", b"UNKNOWN").decode() if isinstance(p.get("SecurityID", b"UNKNOWN"), bytes) else p.get("SecurityID")
        last_price = p.get("LastPrice", 0)
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"[行情] {ts} | {code} | LastPrice = {last_price}")

if __name__ == "__main__":
    print("TORA API Version:", lev2mdapi.CTORATstpLev2MdApi_GetApiVersion())
    api = lev2mdapi.CTORATstpLev2MdApi_CreateTstpLev2MdApi(lev2mdapi.TORA_TSTP_MST_MCAST, True)
    spi = MarketDataSpi(api)
    api.RegisterSpi(spi)
    api.RegisterMulticast(MULTICAST_ADDRESS, LOCAL_IF_ADDRESS, "")
    api.Init()

    try:
        input(">>> 正在接收行情，按回车退出...\n")
    finally:
        api.Release()
