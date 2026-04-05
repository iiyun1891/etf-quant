# check_feature_consistency.py

import sys
import os
import pandas as pd
from datetime import datetime

# 加入项目根目录到 sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# ===== 手动配置路径 =====
PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
OUTPUT_PATH = os.path.join(PROJECT_ROOT, "output")
FEATURE_COL_PATH_ETF = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'output', 'feature_cols_etf.txt'))

# 输出目录
TEST_OUTPUT_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'test_output'))
os.makedirs(TEST_OUTPUT_PATH, exist_ok=True)

# ===== 导入模块 =====
from feature_engineering.base_features_etf import add_base_features_etf
from feature_engineering.rolling_features_etf import add_rolling_features_etf
from deprecated.preprocess_old import preprocess_data

# ===== 构造模拟样本数据 =====
sample_data = {
    "DataTimeStamp": [datetime.now().strftime("%Y-%m-%d %H:%M:%S")],
    "SecurityID": ["510300"],
    "PreClosePrice": [3.5],
    "OpenPrice": [3.52],
    "HighestPrice": [3.55],
    "LowestPrice": [3.48],
    "UpperLimitPrice": [3.85],
    "LowerLimitPrice": [3.15],
    "LastPrice": [3.53],
    "BidPrice1": [3.52],
    "BidVolume1": [100],
    "AskPrice1": [3.54],
    "AskVolume1": [120]
}
df = pd.DataFrame(sample_data)

# ===== 特征工程流程 =====
df = preprocess_data(df)
df = add_base_features_etf(df)
df = add_rolling_features_etf(df)

# ===== 对比字段 =====
with open(FEATURE_COL_PATH_ETF, "r", encoding="utf-8") as f:
    saved_features = [line.split(":")[1].strip() for line in f.readlines() if ":" in line]

generated_columns = df.columns.tolist()

missing = [col for col in saved_features if col not in generated_columns]
extra = [col for col in generated_columns if col not in saved_features]

# ===== 保存字段对比结果 =====
report_path = os.path.join(TEST_OUTPUT_PATH, "field_consistency_check.txt")
with open(report_path, "w") as f:
    f.write("字段一致性检查报告\n")
    f.write(f"总训练字段数: {len(saved_features)}\n")
    f.write(f"推理阶段字段数: {len(generated_columns)}\n\n")
    f.write("缺失字段（训练有，推理无）:\n")
    f.write("\n".join(missing) if missing else "无缺失字段\n")
    f.write("\n\n多余字段（推理有，训练无）:\n")
    f.write("\n".join(extra) if extra else "无多余字段\n")

print("字段对比结果已保存至:", report_path)