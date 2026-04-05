# data_loader/bpv2.py
# batch_limit_up_export.py

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datetime import datetime, timedelta
from config import IS_SERVER, RAW_DATA_PATH
from data_loader.parsed_etf_lv2 import parse_etf_lv2_file
from data_loader.parsed_share_lv2 import parse_share_lv2_file

def get_date_range_from_input():
    start_date_str = input("请输入起始日期 (格式：YYYY-MM-DD): ").strip()
    end_date_str = input("请输入结束日期 (按回车代表仅处理单日): ").strip()
    return convert_to_date_list(start_date_str, end_date_str)

def convert_to_date_list(start_date_str, end_date_str=None):
    try:
        start_date = datetime.strptime(start_date_str, "%Y-%m-%d")
    except ValueError:
        raise ValueError("起始日期格式错误，必须为 YYYY-MM-DD")

    if end_date_str:
        try:
            end_date = datetime.strptime(end_date_str, "%Y-%m-%d")
        except ValueError:
            raise ValueError("结束日期格式错误，必须为 YYYY-MM-DD")
    else:
        end_date = start_date

    days = (end_date - start_date).days
    if days < 0:
        raise ValueError("结束日期不能早于起始日期")

    return [(start_date + timedelta(days=i)).strftime("%Y%m%d") + "_A" for i in range(days + 1)]

def batch_parse_all_lv2(input_root, date_list):
    for date_dir in date_list:
        date_path = os.path.join(input_root, date_dir)

        if not os.path.isdir(date_path):
            print(f"[跳过] 不存在目录: {date_path}")
            continue

        # 处理 ETF
        etf_path = os.path.join(date_path, '合并后(ETF)')
        if os.path.exists(etf_path):
            print(f">>> 开始处理 ETF 日期: {date_dir}")
            for filename in os.listdir(etf_path):
                if filename.endswith('.txt'):
                    fullfilename = os.path.join(etf_path, filename)
                    parse_etf_lv2_file(fullfilename, date_dir)

        # 处理 涨停股票
        stock_path = os.path.join(date_path, '合并后(涨停股票)')
        if os.path.exists(stock_path):
            print(f">>> 开始处理 涨停股票 日期: {date_dir}")
            for filename in os.listdir(stock_path):
                if filename.endswith('.txt'):
                    fullfilename = os.path.join(stock_path, filename)
                    parse_share_lv2_file(fullfilename, date_dir)

        print(f">>> 日期: {date_dir} 全部处理完成\n")

if __name__ == '__main__':
    print(f'当前环境: {"服务器" if IS_SERVER else "本地"}')
    print(f'原始数据目录: {RAW_DATA_PATH}')

    if len(sys.argv) >= 2:
        start_str = sys.argv[1]
        end_str = sys.argv[2] if len(sys.argv) >= 3 else ""
        print(f"[📥] 接收到命令行参数: {start_str} ~ {end_str or start_str}")
        date_list = convert_to_date_list(start_str, end_str)
    else:
        date_list = get_date_range_from_input()

    batch_parse_all_lv2(RAW_DATA_PATH, date_list)
