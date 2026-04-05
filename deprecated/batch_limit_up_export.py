# batch_limit_up_export.py

from datetime import datetime, timedelta
from limit_up.fetch_limit_up import fetch_limit_up_stocks, save_to_csv
from config import LIMIT_UP_SAVE_PATH


def generate_past_n_dates(end_date: str, n_days: int):
    """
    生成从 (end_date - n_days + 1) 到 end_date 的日期列表
    """
    end = datetime.strptime(end_date, "%Y-%m-%d")
    return [(end - timedelta(days=i)).strftime("%Y-%m-%d") for i in range(n_days)][::-1]


if __name__ == "__main__":
    # 设置截止日期（默认今天）
    end_date = datetime.today().strftime("%Y-%m-%d")

    # 设置向前回溯天数
    n_days = 7

    # 获取日期列表
    date_list = generate_past_n_dates(end_date, n_days)

    success_count = 0
    fail_count = 0

    for date_str in date_list:
        try:
            print(f"\n>>> [处理日期] {date_str}")
            df = fetch_limit_up_stocks(date_str)

            if df.empty:
                print(f"[!] {date_str} 无涨停股票（可能是周末/节假日）")
            else:
                save_to_csv(df, date_str, save_path=LIMIT_UP_SAVE_PATH)
                success_count += 1

        except Exception as e:
            print(f"[✗] 处理 {date_str} 出现异常：{e}")
            fail_count += 1

    print(f"\n[✓] 批量涨停提取完成：成功 {success_count} 天，失败 {fail_count} 天，共处理 {len(date_list)} 天")