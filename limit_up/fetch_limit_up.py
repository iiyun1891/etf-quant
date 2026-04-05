# limit_up/fetch_limit_up.py

import os
import pymysql
import pandas as pd
import traceback
from config import STOCK_LIB_MYSQL_SLAVE, LIMIT_UP_SAVE_PATH


def fetch_limit_up_stocks(the_date: str) -> pd.DataFrame:
    """
    提取指定日期的涨停股票列表（普通涨停 or 最高价涨停）
    """
    table_name = 'db_stock.qs_stock_cn_quote_special'
    sql_str = f"""
        SELECT code, if_limit_up, if_limit_up_high, datetime
        FROM {table_name}
        WHERE (if_limit_up=1 OR if_limit_up_high=1)
        AND datetime = (
            SELECT MAX(datetime)
            FROM {table_name}
            WHERE datetime <= %s
        )
    """

    try:
        connection = pymysql.connect(**STOCK_LIB_MYSQL_SLAVE)
        df = pd.read_sql(sql_str, connection, params=[the_date])
    except Exception as e:
        print(f"[错误] 数据库连接或查询失败: {e}")
        traceback.print_exc()
        return pd.DataFrame()
    finally:
        try:
            connection.close()
        except Exception as e:
            print(f"[警告] 数据库关闭失败: {e}")

    if df.empty:
        print(f"[警告] 未找到 {the_date} 的涨停股票数据")

    return df


def save_to_csv(df: pd.DataFrame, the_date: str, save_path: str = LIMIT_UP_SAVE_PATH):
    """
    将涨停股票 DataFrame 保存为 CSV 文件
    """
    if df.empty:
        print(f"[提示] 空数据不保存：{the_date}")
        return

    os.makedirs(save_path, exist_ok=True)
    file_path = os.path.join(save_path, f"涨停股票池_{the_date}.csv")

    try:
        df.to_csv(file_path, index=False, encoding='utf-8-sig')
        print(f"[✓] 涨停股票保存成功：{file_path}")
    except Exception as e:
        print(f"[错误] 保存文件失败: {e}")