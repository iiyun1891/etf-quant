import pandas as pd

def preprocess_data(df):
    """
    标准化 snapshot 字段（简化版本，已移除 AskPx1 / AskPrice1 相关）
    """
    df = df.copy()

    # BidPx1
    if 'BidPx1' not in df.columns:
        if 'BidPrice1' in df.columns:
            df['BidPx1'] = df['BidPrice1']
        else:
            print('[警告] 缺少 BidPrice1，无法生成 BidPx1，填充为0')
            df['BidPx1'] = 0

    # AskPx1
    if 'AskPx1' not in df.columns:
        if 'AskPrice1' in df.columns:
            df['AskPx1'] = df['AskPrice1']
        else:
            print('[警告] 缺少 AskPrice1，无法生成 AskPx1，填充为0')
            df['AskPx1'] = 0

    if 'BidPrice1' in df.columns:
        missing_bid_ratio = (df['BidPrice1'] == 0).mean()
        print(f'[提示] BidPrice1 缺失率: {missing_bid_ratio:.2%}')
    if 'AskPrice1' in df.columns:
        missing_ask_ratio = (df['AskPrice1'] == 0).mean()
        print(f'[提示] AskPrice1 缺失率: {missing_ask_ratio:.2%}')

    # mid 价格：取 BidPx1 与 AskPx1 平均值
    df['mid'] = (df['BidPx1'] + df['AskPx1']) / 2

    # BidVolume1
    if 'BidVolume1' not in df.columns:
        print('[提示] 缺少 BidVolume1，填充为0')
        df['BidVolume1'] = 0

    # AskVolume1
    if 'AskVolume1' not in df.columns:
        print('[提示] 缺少 AskVolume1，填充为0')
        df['AskVolume1'] = 0

    # 强制转换 SecurityID 类型为字符串，防止被误解析为 float 等类型
    if 'SecurityID' in df.columns:
        df['SecurityID'] = df['SecurityID'].astype(str)

    if 'DataTimeStamp' in df.columns and not pd.api.types.is_datetime64_any_dtype(df['DataTimeStamp']):
        df['DataTimeStamp'] = pd.to_datetime(df['DataTimeStamp'])

    return df