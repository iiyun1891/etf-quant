import pandas as pd
import os
from datetime import datetime
from config import PARSED_DATA_ETF_PATH

def clean_float(value):
    """
    清洗字符串中的浮点数，丢弃类似 '1.918@xxx' 中的 @及其后缀
    """
    try:
        return float(str(value).split('@')[0].replace("b'", "").replace("'", ""))
    except ValueError:
        return None  # 出错时返回 None，避免程序崩溃


def convert_lv2_time_5_head(raw_time_str, trading_date_str, is_k_line):
    raw_str = str(raw_time_str)
    if is_k_line:
        if len(raw_str) <= 6:
            raw = raw_str.zfill(6)
            hh = raw[:2]
            mm = raw[2:4]
            ss = raw[4:6]
            ms = "000"
        else:
            raw = raw_str.zfill(8)
            hh = raw[:2]
            mm = raw[2:4]
            ss = raw[4:6]
            ms = raw[6:].ljust(3, "0")
    else:
        raw = raw_str.zfill(8)
        hh = raw[:2]
        mm = raw[2:4]
        ss = raw[4:6]
        ms = raw[6:].ljust(3, "0")
    return f"{trading_date_str[:4]}-{trading_date_str[4:6]}-{trading_date_str[6:8]} {hh}:{mm}:{ss}.{ms}"

def parse_etf_lv2_file(fullfilename, date_folder):
    filename = os.path.basename(fullfilename)
    SecurityID = filename.split('.')[0].split('_')[1]
    if SecurityID.startswith("5") or SecurityID.startswith("6"):
        ExchangeID = 'SH'
    else:
        ExchangeID = 'SZ'

    snapshot_list = []
    # 初始化追踪变量建议放最外层，只运行一次
    current_high = float('-inf')
    current_low = float('inf')

    bid_cache = {'price': None, 'volume': None, 'timestamp': None}
    ask_cache = {'price': None, 'volume': None, 'timestamp': None}
    max_time_diff_ms = 200

    with open(fullfilename, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split(',')
            line_type = parts[0].strip().replace("b'", "").replace("'", "")
            timestamp = None

            if SecurityID.startswith("5"):
                if line_type == 'K':
                    timestamp = convert_lv2_time_5_head(parts[1], date_folder[:8], is_k_line=True)
                    if timestamp:
                        snapshot_list.append({
                            'SecurityID': SecurityID,
                            'ExchangeID': ExchangeID,
                            'DataTimeStamp': timestamp,
                            'LastPrice': None,
                            'HighestPrice': clean_float(parts[4]),
                            'LowestPrice': clean_float(parts[5]),
                            'BidVolume1': int(float(parts[9])),
                            'BidPrice1': clean_float(parts[10]) if len(parts) > 10 else None,
                            'AskVolume1': int(float(parts[11])) if len(parts) > 11 else None,
                            'AskPrice1': clean_float(parts[12]) if len(parts) > 12 else None,
                            'Volume': None,
                            'Side': None,
                            'TradeBSFlag': None,
                            'SourceType': 'K',
                        })
                else:
                    timestamp = convert_lv2_time_5_head(parts[0], date_folder[:8], is_k_line=False)
                    if timestamp:
                        last_price = clean_float(parts[1]) if len(parts) > 1 else None
                        if last_price is not None:
                            #修复lowest_price为0错误 取除0外最低值
                            if last_price > 0:
                                current_low = min(current_low, last_price)
                            current_high = max(current_high, last_price)

                        snapshot_list.append({
                            'SecurityID': SecurityID,
                            'ExchangeID': ExchangeID,
                            'DataTimeStamp': timestamp,
                            'LastPrice': last_price,
                            'HighestPrice': current_high if current_high != float('-inf') else None,
                            'LowestPrice': current_low if current_low != float('inf') else None,
                            'BidVolume1': None,
                            'BidPrice1': None,
                            'AskVolume1': None,
                            'AskPrice1': None,
                            'Volume': int(float(parts[2])) if len(parts) > 2 else None,
                            'Side': parts[4].replace("b'", "").replace("'", "") if len(parts) > 4 else None,
                            'TradeBSFlag': parts[5].replace("b'", "").replace("'", "") if len(parts) > 5 else None,
                            'SourceType': 'Normal',
                        })


            elif SecurityID.startswith("1"):
                if line_type == 'K':
                    timestamp = convert_lv2_time_1_head(parts[1], date_folder[:8])
                    if timestamp:
                        snapshot_list.append({
                            'SecurityID': SecurityID,
                            'ExchangeID': ExchangeID,
                            'DataTimeStamp': timestamp,
                            'LastPrice': clean_float(parts[6]),
                            'HighestPrice': clean_float(parts[4]),
                            'LowestPrice': clean_float(parts[5]),
                            'BidVolume1': int(float(parts[9])),
                            'BidPrice1': clean_float(parts[10]) if len(parts) > 10 else None,
                            'AskVolume1': int(float(parts[11])) if len(parts) > 11 else None,
                            'AskPrice1': clean_float(parts[12]) if len(parts) > 12 else None,
                            'SourceType': 'K',
                            'Volume': None,
                            'Side': None,
                            'TradeBSFlag': None,
                        })
                elif line_type == 'A':
                    try:
                        timestamp = convert_lv2_time_1_head(parts[1], date_folder[:8])
                        if not timestamp:
                            continue
                        price = clean_float(parts[2])
                        volume = None
                        direction = parts[4].replace("b'", "").replace("'", "")
                        now_time = pd.to_datetime(timestamp)
                        write_snapshot = False
                        snapshot_record = {
                            'SecurityID': SecurityID,
                            'ExchangeID': ExchangeID,
                            'DataTimeStamp': timestamp,
                            'SourceType': 'A',
                            'LastPrice': None,
                            'HighestPrice': None,
                            'LowestPrice': None,
                            'Volume': None,
                            'Side': direction,
                            'TradeBSFlag': None,
                        }
                        if direction == '1':
                            bid_cache = {'price': price, 'volume': volume, 'timestamp': now_time}
                            snapshot_record.update({
                                'BidPrice1': price,
                                'BidVolume1': volume,
                                'AskPrice1': ask_cache['price'],
                                'AskVolume1': ask_cache['volume'] if ask_cache['volume'] is not None else 0,
                            })
                            write_snapshot = True  # 不再判断时间差，直接写入

                        elif direction == '2':
                            ask_cache = {'price': price, 'volume': volume, 'timestamp': now_time}
                            snapshot_record.update({
                                'AskPrice1': price,
                                'AskVolume1': volume,
                                'BidPrice1': bid_cache['price'],
                                'BidVolume1': bid_cache['volume'] if bid_cache['volume'] is not None else 0,
                            })
                            write_snapshot = True  # 不再判断时间差，直接写入

                        if write_snapshot:
                            snapshot_list.append(snapshot_record)

                    except Exception as e:
                        print(f"[解析失败] A 行格式错误: {parts}, 错误: {e}")
                elif line_type == 'T':
                    timestamp = convert_lv2_time_1_head(parts[1], date_folder[:8])
                    if timestamp:
                        snapshot_list.append({
                            'SecurityID': SecurityID,
                            'ExchangeID': ExchangeID,
                             'DataTimeStamp': timestamp,
                             'LastPrice': clean_float(parts[2]),
                             'BidVolume1': None,
                             'BidPrice1': None,
                             'AskVolume1': None,
                             'AskPrice1': None,
                             'HighestPrice': None,
                             'LowestPrice': None,
                             'Volume': int(float(parts[3])) if len(parts) > 3 else None,
                             'Side': None,
                             'TradeBSFlag': None,
                             'SourceType': 'T',
                         })

    if snapshot_list:
        df_snapshot = pd.DataFrame(snapshot_list)
        standard_cols = [
            'SecurityID', 'ExchangeID', 'DataTimeStamp',
            'LastPrice', 'HighestPrice', 'LowestPrice',
            'BidVolume1', 'BidPrice1', 'AskVolume1', 'AskPrice1',
            'Volume', 'Side', 'TradeBSFlag',  'SourceType'
        ]
        df_snapshot = df_snapshot.reindex(columns=standard_cols)

        # 仅对 K 行的挂单字段进行前向填充，其它行（如 Normal）保留原始空值
        fill_cols = ['BidPrice1', 'BidVolume1', 'AskPrice1', 'AskVolume1']
        is_k = df_snapshot['SourceType'] == 'K'
        df_snapshot.loc[is_k, fill_cols] = df_snapshot.loc[is_k, fill_cols].ffill()
        # 排序
        df_snapshot = df_snapshot.sort_values(by='DataTimeStamp').reset_index(drop=True)
        # 将所有等于 0 的数值字段统一转换为 None
        df_snapshot = df_snapshot.applymap(lambda x: None if isinstance(x, (int, float)) and x == 0 else x)
        # 保存
        target_path = os.path.join(PARSED_DATA_ETF_PATH, date_folder)
        os.makedirs(target_path, exist_ok=True)
        df_snapshot.to_csv(os.path.join(target_path, f"{SecurityID}.{ExchangeID}_snapshot.csv"), index=False)
        print(f'[✓] {filename} 已完成，类型统计: {df_snapshot.SourceType.value_counts().to_dict()}')


def convert_lv2_time_1_head(raw_time_str, trading_date_str):
    raw = str(raw_time_str).zfill(9)
    hh = raw[0:2]
    mm = raw[2:4]
    ss = raw[4:6]
    ms = raw[6:9]
    return f"{trading_date_str[:4]}-{trading_date_str[4:6]}-{trading_date_str[6:8]} {hh}:{mm}:{ss}.{ms}"