import subprocess
import time
import os
import pandas as pd
import re
import threading

# 定位输出目录
OUTPUT_PATH = os.path.join(os.path.dirname(__file__), "output")

# 扫描模型文件
model_list = sorted([f for f in os.listdir(OUTPUT_PATH) if f.startswith("model_h") and f.endswith(".pkl")])
pattern = re.compile(r"model_h(\d+)t(\d+)\.pkl")
models = []

for fname in model_list:
    match = pattern.match(fname)
    if match:
        h = int(match.group(1))
        t_raw = match.group(2)
        t_float = float(f"0.{t_raw}")
        models.append({
            "path": fname,
            "h": h,
            "t": t_float,
            "t_raw": t_raw
        })

if not models:
    print("未发现模型文件，程序结束")
    exit(1)

results = []

for model in models:
    print("--------------------------------------------------")
    print(f"正在测试模型: {model['path']} (h={model['h']}, t={model['t']})")
    print("--------------------------------------------------")

    # 启动子进程运行 mr_ev1.py，传递 --no-trade 参数以避免实盘交互
    proc = subprocess.Popen([
        "python", "mr_ev1.py", model["path"], "--no-trade"
    ])

    stop_flag = threading.Event()

    def wait_for_enter():
        input("按回车手动终止当前模型测试...\n")
        stop_flag.set()

    threading.Thread(target=wait_for_enter, daemon=True).start()

    # 等待 10 分钟（快速测试模式），或手动回车终止
    start_time = time.time()
    duration = 10 * 60  # 10 分钟
    while time.time() - start_time < duration:
        if stop_flag.is_set():
            print("检测到手动退出信号，准备终止当前子进程...")
            break
        time.sleep(1)

    # 强制结束
    proc.terminate()
    proc.wait()
    print(f"子进程已结束: {model['path']}")

    # 构造准确率文件路径
    acc_name = f"acc_h{model['h']}t{model['t_raw']}.csv"
    acc_path = os.path.join(OUTPUT_PATH, acc_name)

    if os.path.exists(acc_path):
        try:
            df = pd.read_csv(acc_path)
            if not df.empty:
                last_row = df.iloc[-1]
                acc = last_row["acc"]
                acc_up = last_row["up_acc"]
                acc_down = last_row["down_acc"]

                results.append({
                    "model": model["path"],
                    "h": model["h"],
                    "t": model["t"],
                    "acc": acc,
                    "acc_up": acc_up,
                    "acc_down": acc_down
                })

                print(f"模型 {model['path']} 的准确率为：{acc:.2%}，上涨准确率：{acc_up:.2%}，下跌准确率：{acc_down:.2%}")
            else:
                print("该模型无预测数据")
        except Exception as e:
            print(f"读取准确率文件失败: {e}")
    else:
        print("未找到准确率文件:", acc_path)

# 汇总评估结果
if results:
    df_result = pd.DataFrame(results)
    df_result.sort_values(by="acc", ascending=False, inplace=True)

    result_path = os.path.join(OUTPUT_PATH, "model_eval_summary.csv")
    df_result.to_csv(result_path, index=False)
    print(f"\n所有模型评估结果已写入: {result_path}")

    best = df_result.iloc[0]
    print(f"\n最优模型为: {best['model']}，准确率为：{best['acc']:.2%}")
else:
    print("所有模型测试失败，未生成评估结果文件")