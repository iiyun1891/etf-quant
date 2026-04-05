# bmv2.py - 回测脚本（自动推断模型 + 特征列 + 标签）

import sys
import os
import re
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import accuracy_score

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from config import OUTPUT_PATH, PARSED_DATA_ETF_PATH
from deprecated.preprocess_old import preprocess_data
from feature_engineering.base_features_etf import add_base_features_etf
from feature_engineering.rolling_features_etf import add_rolling_features_etf
from label_generator.lbv2 import generate_label_etf

# ===== 自动识别模型列表 =====
model_list = sorted([f for f in os.listdir(OUTPUT_PATH) if f.startswith("model_h") and f.endswith(".pkl")])
pattern = re.compile(r"model_h(\d+)t(\d+)\.pkl")

model_map = {}
print("可用模型列表：")
for i, fname in enumerate(model_list, 1):
    match = pattern.match(fname)
    if match:
        h = int(match.group(1))
        t_raw = match.group(2)
        t = float(f"0.{t_raw}")
        model_map[str(i)] = {"filename": fname, "h": h, "t": t}
        print(f" {i}. {fname} (HORIZON={h}, THRESHOLD={t})")

if not model_map:
    print("[错误] 未找到模型文件，程序终止")
    sys.exit(1)

# ===== 用户选择模型编号 =====
selection = input("请输入模型编号：").strip()
if selection not in model_map:
    print("无效选择，程序终止")
    sys.exit(1)

selected = model_map[selection]
model_filename = selected["filename"]
HORIZON = selected["h"]
THRESHOLD = selected["t"]
tag = model_filename.replace("model_", "").replace(".pkl", "")

model_path = os.path.join(OUTPUT_PATH, model_filename)
feature_path = os.path.join(OUTPUT_PATH, f"feature_cols_{tag}.txt")

# ===== 日期输入 =====
start_str = input("请输入回测开始日期（YYYY-MM-DD）：").strip()
end_str = input("请输入回测结束日期（可留空，默认单日）：").strip()

start_date = datetime.strptime(start_str, "%Y-%m-%d").date()
end_date = datetime.strptime(end_str, "%Y-%m-%d").date() if end_str else start_date
date_list = [(start_date + timedelta(days=i)).strftime("%Y%m%d") + "_A" for i in range((end_date - start_date).days + 1)]

# ===== 加载模型和特征列 =====
model = joblib.load(model_path)
if not os.path.exists(feature_path):
    raise FileNotFoundError(f"[错误] 未找到特征列文件: {feature_path}")
with open(feature_path, "r") as f:
    feature_cols = [line.strip() for line in f if line.strip()]
print(f">>> 加载模型: {model_filename}")
print(f">>> 特征列共 {len(feature_cols)} 个")

# ===== 回测主循环 =====
total_samples = correct_samples = label_0_total = label_0_correct = label_1_total = label_1_correct = 0

for date_str in date_list:
    date_folder = os.path.join(PARSED_DATA_ETF_PATH, date_str)
    if not os.path.exists(date_folder):
        print(f"[跳过] 目录不存在: {date_folder}")
        continue

    print(f"\n>>> 回测日期：{date_str}")
    for filename in os.listdir(date_folder):
        if not filename.endswith("_snapshot.csv"):
            continue

        file_path = os.path.join(date_folder, filename)
        code = filename.replace("_snapshot.csv", "")
        print(f"[回测] {code}...")

        try:
            df = pd.read_csv(file_path)
            df = preprocess_data(df)
            df = add_base_features_etf(df)
            df = add_rolling_features_etf(df)
            df = generate_label_etf(df, horizon=HORIZON, threshold=THRESHOLD, debug=False)

            df = df.replace([np.inf, -np.inf], np.nan)
            df = df.dropna(subset=feature_cols + ["target"])
            df = df.sort_values("DataTimeStamp").reset_index(drop=True)

            if df.empty:
                print("[跳过] 无有效数据")
                continue

            pred = model.predict(df[feature_cols])
            true = df["target"]
            total = len(df)
            acc = accuracy_score(true, pred)

            total_samples += total
            correct_samples += int(acc * total)

            for label in [0, 1]:
                mask = true == label
                correct = (pred[mask] == true[mask]).sum()
                if label == 0:
                    label_0_total += mask.sum()
                    label_0_correct += correct
                else:
                    label_1_total += mask.sum()
                    label_1_correct += correct

        except Exception as e:
            print(f"[跳过] 回测失败: {code}, 错误: {e}")

# ===== 输出结果 =====
acc_total = correct_samples / total_samples if total_samples > 0 else 0
acc_0 = label_0_correct / label_0_total if label_0_total > 0 else 0
acc_1 = label_1_correct / label_1_total if label_1_total > 0 else 0

summary_df = pd.DataFrame([{
    "总样本数": total_samples,
    "总准确率": round(acc_total, 4),
    "看跌准确率 (label=0)": round(acc_0, 4),
    "看涨准确率 (label=1)": round(acc_1, 4)
}])

print("\n回测完成，汇总结果如下：")
print(summary_df.to_string(index=False))

output_csv = os.path.join(OUTPUT_PATH, f"backtest_summary_{tag}.csv")
summary_df.to_csv(output_csv, index=False, encoding="utf-8-sig")
print(f"\n结果已保存至: {output_csv}")