import os
import pandas as pd
from datetime import datetime, timedelta

def load_limit_up_stocks(limit_up_dir, date_str=None):
    """
    从涨停列表中加载 SH/SZ 股票池
    :param limit_up_dir: 涨停股票 CSV 所在目录
    :param date_str: 指定日期字符串（格式: YYYYMMDD），默认为昨天
    :return: SH_Securities, SZ_Securities（均为 bytes 列表）
    """
    if date_str is None:
        date_str = (datetime.now() - timedelta(days=1)).strftime("%Y%m%d")

    csv_path = os.path.join(limit_up_dir, f"{date_str}.csv")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"[错误] 找不到涨停股票列表: {csv_path}")

    df = pd.read_csv(csv_path)

    sh_codes = df[df['ExchangeID'] == 'SH']['SecurityID'].astype(str).apply(lambda x: b"{:0>6}".format(x)).tolist()
    sz_codes = df[df['ExchangeID'] == 'SZ']['SecurityID'].astype(str).apply(lambda x: b"{:0>6}".format(x)).tolist()

    return sh_codes, sz_codes

# 示例用法（你可以在 mr_sv1.py 中调用）
if __name__ == '__main__':
    SH_Securities, SZ_Securities = load_limit_up_stocks("./limit_up_list")
    print("SH_Securities =", SH_Securities)
    print("SZ_Securities =", SZ_Securities)