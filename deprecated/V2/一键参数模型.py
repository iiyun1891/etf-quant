#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import subprocess
from datetime import datetime
import pandas as pd

# ===== 自动调用 sbv2.py（传入 y 参数 + 设置环境变量） =====
def run_sbv2(start_date, end_date):
    print("[RUN] 正在运行 sbv2.py 搜索标签分布...")
    sbv2_path = os.path.join(os.path.dirname(__file__), "parameter_check", "sbv2.py")
    if not os.path.exists(sbv2_path):
        print(f"[ERR] sbv2.py 不存在: {sbv2_path}")
        sys.exit(1)

    env = os.environ.copy()
    env["IS_SERVER"] = "1"

    try:
        subprocess.run(
            ["python3", sbv2_path, "y", start_date, end_date],
            check=True,
            env=env
        )
    except subprocess.CalledProcessError as e:
        print("[ERR] sbv2 执行失败:", e)
        sys.exit(1)

# ===== 检查 sbv2 是否已执行 =====
def sbv2_already_executed():
    from config import OUTPUT_PATH
    result_path = os.path.join(OUTPUT_PATH, "label_distribution_results.csv")
    if not os.path.exists(result_path):
        return False

    try:
        df = pd.read_csv(result_path)
    except Exception:
        return False

    if df.empty or len(df) < 3:
        return False

    top3 = df.head(3)[["horizon", "threshold"]].values.tolist()
    for h, t in top3:
        h_str = f"h{int(h)}"
        t_str = str(t).split(".")[1].rstrip("0")
        tag = f"{h_str}t{t_str}"
        expected = [
            f"labeled_data_{tag}.csv",
            f"feature_cols_{tag}.txt",
            f"horizon_threshold_{tag}.csv"
        ]
        from config import OUTPUT_PATH  # ✅ 放内部确保先设了 IS_SERVER
        if not all(os.path.exists(os.path.join(OUTPUT_PATH, f)) for f in expected):
            return False

    return True

# ===== 读取 top3 最佳参数 =====
def load_top3_params():
    from config import OUTPUT_PATH
    result_path = os.path.join(OUTPUT_PATH, "label_distribution_results.csv")
    df = pd.read_csv(result_path)
    top3 = df.head(3)[["horizon", "threshold"]].values.tolist()
    print("\n[OK] Top3 参数组合：")
    for i, (h, t) in enumerate(top3, 1):
        print(f" - 组合{i}: horizon={h}, threshold={t}")
    return top3

# ===== 自动调用 tev2.py 训练模型 =====
def run_tev2(h, t):
    print(f"\n[TRAIN] 正在训练模型: h={h}, t={t}")
    tev2_path = os.path.join(os.path.dirname(__file__), "model", "tev2.py")
    if not os.path.exists(tev2_path):
        print(f"[ERR] tev2.py 不存在: {tev2_path}")
        return

    env = os.environ.copy()
    env["IS_SERVER"] = "1"

    try:
        subprocess.run(
            ["python3", tev2_path, "y", str(h), str(t)],
            check=True,
            env=env
        )
    except subprocess.CalledProcessError as e:
        print(f"[ERR] tev2 执行失败: h={h}, t={t}", e)

# ===== 主程序入口 =====
def main():
    # 最优先设置环境变量，避免 config.py 弹出交互
    os.environ["IS_SERVER"] = "1"

    print("[DATE] 请输入日期范围用于搜索标签分布")
    start_str = input("起始日期（YYYY-MM-DD）：").strip()
    end_str = input("结束日期（YYYY-MM-DD，可留空=单日）：").strip() or start_str

    try:
        _ = datetime.strptime(start_str, "%Y-%m-%d")
        _ = datetime.strptime(end_str, "%Y-%m-%d")
    except Exception:
        print("[ERR] 日期格式错误，请使用 YYYY-MM-DD")
        return

    # Step 1: 判断 sbv2 是否已执行
    if sbv2_already_executed():
        print("[SKIP] 检测到 sbv2 已执行，跳过参数搜索，直接进入模型训练...")
    else:
        run_sbv2(start_str, end_str)

    # Step 2: 获取 top3 组合
    top3_params = load_top3_params()

    # Step 3: 分别训练每组参数
    for idx, (h, t) in enumerate(top3_params, 1):
        print(f"\n[STEP] 开始训练第 {idx} 个模型：")
        run_tev2(h, t)

    print("\n[DONE] 所有模型训练完成！")

if __name__ == "__main__":
    main()
