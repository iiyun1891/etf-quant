# batch_limit_up.py
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datetime import datetime, timedelta
from fetch_limit_up import fetch_limit_up_stocks, save_to_csv
from config import LIMIT_UP_SAVE_PATH

def generate_date_range(start_str, end_str=None):
    start_date = datetime.strptime(start_str, "%Y-%m-%d")
    if end_str:
        end_date = datetime.strptime(end_str, "%Y-%m-%d")
    else:
        end_date = start_date
    delta = (end_date - start_date).days
    return [(start_date + timedelta(days=i)).strftime("%Y-%m-%d") for i in range(delta + 1)]

if __name__ == "__main__":
    # ✅ 支持命令行传参或交互输入
    if len(sys.argv) >= 2:
        start_str = sys.argv[1]
        end_str = sys.argv[2] if len(sys.argv) >= 3 else ""
        print(f"[📥] 接收到命令行参数: {start_str} ~ {end_str or start_str}")
    else:
        start_str = input("请输入开始日期（格式：YYYY-MM-DD）：").strip()
        end_str = input("请输入结束日期（格式：YYYY-MM-DD，可留空为单日）：").strip()

    try:
        date_list = generate_date_range(start_str, end_str if end_str else None)
    except ValueError:
        print("[错误] 日期格式不正确，应为 YYYY-MM-DD")
        sys.exit(1)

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
                print(f"[✓] 涨停股票提取完成：{date_str}")
                success_count += 1

        except Exception as e:
            print(f"[✗] 处理 {date_str} 出现异常：{e}")
            fail_count += 1

    print(f"\n[完成] 共处理 {len(date_list)} 天：成功 {success_count} 天，失败 {fail_count} 天")
