# batch_limit_up_export.py
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datetime import datetime
from fetch_limit_up import fetch_limit_up_stocks, save_to_csv
from config import LIMIT_UP_SAVE_PATH, STOCK_LIB_MYSQL_SLAVE

if __name__ == "__main__":
    # 手动输入目标日期
    date_str = input("请输入要提取的涨停日期（格式：YYYY-MM-DD）：").strip()

    try:
        # 校验日期格式
        datetime.strptime(date_str, "%Y-%m-%d")

        print(f"\n>>> [处理日期] {date_str}")
        df = fetch_limit_up_stocks(date_str)

        if df.empty:
            print(f"[!] {date_str} 无涨停股票（可能是周末/节假日）")
        else:
            save_to_csv(df, date_str, save_path=LIMIT_UP_SAVE_PATH)
            print(f"[✓] 涨停股票提取完成：{date_str}")

    except ValueError:
        print("[错误] 日期格式不正确，应为 YYYY-MM-DD")
    except Exception as e:
        print(f"[✗] 提取过程中出现异常：{e}")
