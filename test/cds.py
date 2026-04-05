#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
from datetime import datetime, timedelta

# 参数设置
PARSED_ETF_DIR = "/data1/parsed_data/ETF"
PARSED_SHARE_DIR = "/data1/parsed_data/share"
CLEAN_DATA_DIR = "/data1/clean_data"

def is_folder_ready(folder_path):
    return os.path.isdir(folder_path) and any(f.endswith(".csv") for f in os.listdir(folder_path))

def check_day(date_obj):
    date_raw = date_obj.strftime("%Y%m%d")
    date_dash = date_obj.strftime("%Y-%m-%d")

    etf_path = os.path.join(PARSED_ETF_DIR, f"{date_raw}_A")
    share_path = os.path.join(PARSED_SHARE_DIR, f"{date_raw}_A")

    clean_txt_dirs = [
        os.path.join(CLEAN_DATA_DIR, "合并后(涨停股票)"),
        os.path.join(CLEAN_DATA_DIR, "合并后(股票)"),
        os.path.join(CLEAN_DATA_DIR, "合并后(ETF)")
    ]
    # Removed the [OK] checks here, just return the date string
    status = f"{date_dash} 数据完整"
    return status

def main():
    def has_enough_files(folder, ext, min_count=10):
        if not os.path.isdir(folder):
            return False
        try:
            return sum(
                1 for f in os.listdir(folder)
                if os.path.isfile(os.path.join(folder, f)) and f.endswith(ext)
            ) >= min_count
        except Exception as e:
            print(f"[DEBUG] 检查 {folder} 失败: {e}")
            return False

    log_path = "check_failed_dates.txt"
    with open(log_path, "w") as log:
        log.write("以下日期数据不完整:\n")

    start_str = input("请输入起始日期（YYYY-MM-DD）：").strip()
    end_str = input("请输入结束日期（YYYY-MM-DD，留空表示只检查一天）：").strip()
    if not end_str:
        end_str = start_str

    try:
        start_date = datetime.strptime(start_str, "%Y-%m-%d")
        end_date = datetime.strptime(end_str, "%Y-%m-%d")
    except ValueError:
        print("[ERR] 日期格式错误，请使用 YYYY-MM-DD")
        return

    current = start_date
    print("\n=== 检查结果 ===")
    while current <= end_date:
        date_raw = current.strftime("%Y%m%d")
        date_dash = current.strftime("%Y-%m-%d")
        etf_dir = os.path.join(PARSED_ETF_DIR, f"{date_raw}_A")
        share_dir = os.path.join(PARSED_SHARE_DIR, f"{date_raw}_A")
        clean_root = os.path.join(CLEAN_DATA_DIR, f"{date_raw}_A")
        if not (os.path.isdir(etf_dir) or os.path.isdir(share_dir) or os.path.isdir(clean_root)):
            current += timedelta(days=1)
            continue

        parsed_ok = True
        if not has_enough_files(etf_dir, ".csv"):
            print(f"[DEBUG] {date_dash} - ETF 不存在或不足10个 .csv 文件")
            parsed_ok = False
        if not has_enough_files(share_dir, ".csv"):
            print(f"[DEBUG] {date_dash} - SHARE 不存在或不足10个 .csv 文件")
            parsed_ok = False

        clean_ok = True
        for name in ["合并后(ETF)", "合并后(股票)", "合并后(涨停股票)"]:
            subdir = os.path.join(CLEAN_DATA_DIR, f"{date_raw}_A", name)
            if not os.path.isdir(subdir):
                print(f"[DEBUG] {date_dash} - {name} 目录不存在")
                clean_ok = False
                break
            file_count = sum(
                1 for f in os.listdir(subdir)
                if os.path.isfile(os.path.join(subdir, f)) and f.endswith(".txt")
            )
            if file_count < 10:
                print(f"[DEBUG] {date_dash} - {name} 仅有 {file_count} 个 .txt 文件，视为不完整")
                clean_ok = False
                break

        if parsed_ok and clean_ok:
            print(check_day(current))
        else:
            print(f"{date_dash} | [SKIP] 数据不完整，跳过检查")
            with open(log_path, "a") as log:
                log.write(f"{date_dash} 数据不完整\n")
        current += timedelta(days=1)

if __name__ == "__main__":
    main()