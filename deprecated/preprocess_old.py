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

    # 彻底移除 AskPx1 构造，不再构建也不打印

    # BidVolume1
    if 'BidVolume1' not in df.columns:
        df['BidVolume1'] = 0

    # AskVolume1
    if 'AskVolume1' not in df.columns:
        df['AskVolume1'] = 0

    return df