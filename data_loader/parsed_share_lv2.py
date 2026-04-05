def convert_lv2_time(raw_time_str, trading_date_str):
    raw = raw_time_str.zfill(6)[:6]
    hh = raw[0:2]
    mm = raw[2:4]
    ss = raw[4:6]
    return f"{trading_date_str[:4]}-{trading_date_str[4:6]}-{trading_date_str[6:8]} {hh}:{mm}:{ss}"
# data_loader/parse_share_lv2.py

import pandas as pd
import os
from config import PARSED_DATA_SHARE_PATH
from datetime import datetime

def parse_share_lv2_file(fullfilename, date_folder):
    """专门处理股票（解析K线、逐笔成交、订单簿）"""
    filename = os.path.basename(fullfilename)
    SecurityID = filename.split('.')[0].split('_')[1]
    ExchangeID = 'SH' if SecurityID[0] == '6' else 'SZ'

    snapshot_list = []
    trade_list = []
    order_list = []

    with open(fullfilename, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split(',')
            if parts[0] == 'K':
                snapshot_list.append({
                    'SecurityID': SecurityID,
                    'ExchangeID': ExchangeID,
                    'DataTimeStamp': convert_lv2_time(parts[1], date_folder[:8]),
                    'PreClosePrice': float(parts[2]),
                    'OpenPrice': float(parts[3]),
                    'HighestPrice': float(parts[4]),
                    'LowestPrice': float(parts[5]),
                    'LastPrice': float(parts[6]),
                    'UpperLimitPrice': float(parts[7]),
                    'LowerLimitPrice': float(parts[8]),
                    'BidVolume1': int(parts[9]),
                    'BidPrice1': float(parts[10])
                })
            elif parts[0] == 'B':
                trade_list.append({
                    'SecurityID': SecurityID,
                    'ExchangeID': ExchangeID,
                    'TickTimeRaw': int(parts[1]),
                    'TickTime': convert_lv2_time(parts[1], date_folder[:8]),
                    'Price': float(parts[2]),
                    'Volume': int(parts[3]),
                    'Side': parts[4],
                    'TypeCode': int(parts[5])
                })
            elif parts[0] == 'Q':
                order_list.append({
                    'SecurityID': SecurityID,
                    'ExchangeID': ExchangeID,
                    'DataTimeStamp': convert_lv2_time(parts[1], date_folder[:8]),
                    'BidPrice1': float(parts[2]),
                    'BidVolume1': int(parts[3]),
                    'BidPrice2': float(parts[4]),
                    'BidVolume2': int(parts[5]),
                    'BidPrice3': float(parts[6]),
                    'BidVolume3': int(parts[7]),
                    'BidPrice4': float(parts[8]),
                    'BidVolume4': int(parts[9]),
                    'BidPrice5': float(parts[10]),
                    'BidVolume5': int(parts[11]),
                    'AskPrice1': float(parts[12]),
                    'AskVolume1': int(parts[13]),
                    'AskPrice2': float(parts[14]),
                    'AskVolume2': int(parts[15]),
                    'AskPrice3': float(parts[16]),
                    'AskVolume3': int(parts[17]),
                    'AskPrice4': float(parts[18]),
                    'AskVolume4': int(parts[19]),
                    'AskPrice5': float(parts[20]),
                    'AskVolume5': int(parts[21])
                })

    target_path = os.path.join(PARSED_DATA_SHARE_PATH, date_folder)
    os.makedirs(target_path, exist_ok=True)

    if snapshot_list:
        df_snapshot = pd.DataFrame(snapshot_list)
        df_snapshot.to_csv(os.path.join(target_path, f"{SecurityID}.{ExchangeID}_snapshot.csv"), index=False)
    if trade_list:
        df_trade = pd.DataFrame(trade_list)
        df_trade.to_csv(os.path.join(target_path, f"{SecurityID}.{ExchangeID}_trade.csv"), index=False)
    if order_list:
        df_order = pd.DataFrame(order_list)
        df_order.to_csv(os.path.join(target_path, f"{SecurityID}.{ExchangeID}_order.csv"), index=False)

    print(f'[✓] {filename} 已完成 (股票-KBQ)')