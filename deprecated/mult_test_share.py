# mult_test_share.py

import os
import sys
import time
from config import IS_SERVER, PARSED_DATA_SHARE_PATH

def main():
    print(f"========== 当前环境: {'服务器' if IS_SERVER else '本地'} ==========")
    print("========== 测试模式: SHARE ==========")

    data_path = PARSED_DATA_SHARE_PATH
    print(f"========== SHARE 测试数据目录: {data_path} ==========")

    if not os.path.exists(data_path):
        print(f"[错误] 测试目录不存在: {data_path}")
        sys.exit(1)

    # 获取所有合法的日期文件夹
    date_list = sorted([
        d for d in os.listdir(data_path)
        if d.endswith('_A') and d[:-2].isdigit() and os.path.isdir(os.path.join(data_path, d))
    ])

    if not date_list:
        print(f"[警告] 未找到任何待测试的日期目录: {data_path}")
        sys.exit(0)

    print(f"========== 待测试日期数量: {len(date_list)} ==========")
    print(f"待测试日期列表: {date_list}")

    # 日志目录
    log_dir = "log"
    os.makedirs(log_dir, exist_ok=True)

    summary = []

    for date_folder in date_list:
        print(f"\n>>> 正在测试日期: {date_folder}")
        log_path = os.path.join(log_dir, f"{date_folder}_SHARE.txt")
        start_time = time.time()

        cmd = f"python3 main_local_test_share.py {date_folder} > {log_path} 2>&1"
        ret = os.system(cmd)
        duration = time.time() - start_time

        if ret == 0:
            print(f"✓ 测试完成: {date_folder}，耗时 {duration:.2f} 秒")
            summary.append((date_folder, "成功", duration, "-"))
        else:
            print(f"✕ 测试失败: {date_folder}，日志保存在 {log_path}")
            summary.append((date_folder, "失败", duration, f"返回码 {ret}"))

    print("\n========== SHARE 测试汇总 ==========")
    print("{:<15} {:<10} {:<10} {}".format("日期", "状态", "耗时(秒)", "备注"))
    print("-" * 50)
    for date, status, dur, note in summary:
        print(f"{date:<15} {status:<10} {dur:<10.2f} {note}")

    print("\n>>> 所有 SHARE 测试已完成 ✓")

if __name__ == "__main__":
    main()