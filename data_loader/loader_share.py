import pandas as pd

def load_data_share(snapshot_df, trade_df=None):
    """
    加载 股票 SHARE 的数据
    snapshot_df: snapshot 的 dataframe
    trade_df: trade 的 dataframe，可以为 None
    """
    df = snapshot_df.copy()

    # 筛选出 股票 SHARE 的数据（SecurityID 不是以 5 或 1 开头）
    mask = ~(df['SecurityID'].astype(str).str.startswith(('5', '1')))
    df = df[mask]

    # 判断有没有 trade 数据
    if trade_df is not None and not trade_df.empty:
        merge_cols = ['SecurityID', 'ExchangeID', 'DataTimeStamp']
        df = pd.merge(df, trade_df, how='left', on=merge_cols)

    return df