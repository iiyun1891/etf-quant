#!/usr/bin/env python
# -*- coding: utf-8 -*-

import sys
import os
import pandas as pd
from datetime import datetime, timedelta

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from deprecated.backtest_model import backtest_model
from deprecated.preprocess_old import preprocess_data
from feature_engineering.base_features_etf import add_base_features_etf
from feature_engineering.rolling_features_etf import add_rolling_features_etf
from label_generator import generate_label_etf
from config import (
    MODEL_PATH_ETF,
    PARSED_DATA_ETF_PATH,
    BACKTEST_OUTPUT_ETF,
    HORIZON
)

# 输入日期
start_str = input("请输入回测开始日期（格式 YYYY-MM-DD）：").strip()
end_str = input("请输入回测结束日期（可空，默认同起始日期）：").strip() or start_str

start_date = datetime.strptime(start_str, "%Y-%m-%d").date()
end_date = datetime.strptime(end_str, "%Y-%m-%d").date()

# 构造回测日期列表
date_list = [
    (start_date + timedelta(days=i)).strftime("%Y%m%d") + "_A"
    for i in range((end_date - start_date).days + 1)
]

# 初始化统计量
total_samples = 0
correct_samples = 0
label_1_total = 0
label_1_correct = 0
label_n1_total = 0
label_n1_correct = 0

# 回测主流程
for snapshot_dirname in date_list:
    SNAPSHOT_FOLDER = os.path.join(PARSED_DATA_ETF_PATH, snapshot_dirname)
    if not os.path.exists(SNAPSHOT_FOLDER):
        print(f"[跳过] snapshot 目录不存在: {SNAPSHOT_FOLDER}")
        continue

    print(f"\n>>> 回测日期：{snapshot_dirname}")
    for filename in os.listdir(SNAPSHOT_FOLDER):
        if not filename.endswith("_snapshot.csv"):
            continue

        code = filename.replace("_snapshot.csv", "")
        snapshot_path = os.path.join(SNAPSHOT_FOLDER, filename)
        print(f"[回测] {code} ...")

        try:
            stat = backtest_model(
                snapshot_csv_path=snapshot_path,
                model_path=MODEL_PATH_ETF,
                feature_cols=None,
                preprocess_fn=preprocess_data,
                base_feature_fn=add_base_features_etf,
                rolling_feature_fn=add_rolling_features_etf,
                label_fn=generate_label_etf,
                horizon=HORIZON,
                output_dir=None,
                return_stat=True
            )
            if stat:
                total_samples += stat[0]
                correct_samples += int(stat[0] * stat[1])
                label_1_total += stat[2]
                label_1_correct += int(stat[2] * stat[3])
                label_n1_total += stat[6]
                label_n1_correct += int(stat[6] * stat[7])

        except Exception as e:
            print(f"[跳过] 回测失败: {code}，原因: {str(e)}")

# 汇总输出
overall_acc = correct_samples / total_samples if total_samples > 0 else 0
up_acc = label_1_correct / label_1_total if label_1_total > 0 else 0
down_acc = label_n1_correct / label_n1_total if label_n1_total > 0 else 0

summary_df = pd.DataFrame([{
    "总样本数": total_samples,
    "总准确率": round(overall_acc, 4),
    "看涨准确率 (label=1)": round(up_acc, 4),
    "看跌准确率 (label=-1)": round(down_acc, 4)
}])

os.makedirs(BACKTEST_OUTPUT_ETF, exist_ok=True)
output_csv = os.path.join(BACKTEST_OUTPUT_ETF, "backtest_summary_simple.csv")
summary_df.to_csv(output_csv, index=False, encoding="utf-8-sig")

print()
print("回测完成。")
print(f"结果已保存至: {output_csv}")