import os
import time
import warnings

# 忽略RuntimeWarning，比如 divide by zero
warnings.filterwarnings("ignore", category=RuntimeWarning)

# 日志目录
log_dir = "./log"

# 目标数据目录
data_path = "/data1/parsed_data/ETF"

# 自动创建日志目录
if not os.path.exists(log_dir):
    os.makedirs(log_dir)
    print(f">>> 创建日志目录 {log_dir}")

# 读取所有日期文件夹
dates = sorted([
    d for d in os.listdir(data_path)
    if os.path.isdir(os.path.join(data_path, d))
])

print(f">>> 检测到 {len(dates)} 个日期文件夹")
print(f">>> 开始批量测试...\n")

# 总结表
summary = []

for date in dates:
    print(f">>> 正在测试日期: {date}")

    log_file = os.path.join(log_dir, f"{date}_ETF.txt")
    start_time = time.time()

    try:
        date_folder = os.path.join(data_path, date)
        if not os.path.exists(date_folder):
            msg = f"【跳过】{date} 日期目录不存在，跳过\n"
            print(msg)
            summary.append((date, "跳过", 0, "日期目录不存在"))
            continue

        # ⚡️ 改正：只检查日期目录存在即可，不检查 snapshot.csv！
        cmd = f"python3 main_local_test_etf.py {date}"
        ret = os.system(cmd)
        duration = time.time() - start_time

        if ret == 0:
            result = f"【成功】{date} 测试完成，耗时 {duration:.2f} 秒\n"
            summary.append((date, "成功", duration, "-"))
        else:
            result = f"【错误】{date} 测试失败，返回码 {ret}，耗时 {duration:.2f} 秒\n"
            summary.append((date, "失败", duration, f"返回码 {ret}"))

        print(result)

        with open(log_file, "a") as f:
            f.write(result)

    except Exception as e:
        duration = time.time() - start_time
        error_msg = f"【异常】{date} 出现异常: {str(e)}，耗时 {duration:.2f} 秒\n"
        print(error_msg)
        summary.append((date, "异常", duration, str(e)))

        with open(log_file, "a") as f:
            f.write(error_msg)

# 最后打印总结
print("\n>>> 测试汇总报告 📝\n")
print("{:<15} {:<10} {:<10} {}".format("日期", "状态", "耗时(秒)", "备注"))
print("-" * 50)
for record in summary:
    date, status, duration, comment = record
    print(f"{date:<15} {status:<10} {duration:<10.2f} {comment}")

print("\n>>> 全部测试完成 ✅")
