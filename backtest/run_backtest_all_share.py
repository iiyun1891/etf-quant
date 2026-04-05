import os
from deprecated.backtest_model import backtest_model
from deprecated.preprocess_old import preprocess_data
from feature_engineering.base_features_share import add_base_features_share
from feature_engineering.rolling_features_share import add_rolling_features_share
from label_generator import generate_label_share

# 引入 config 中的统一参数
from config import MODEL_PATH_SHARE, BACKTEST_OUTPUT_SHARE, FUTURE_SECONDS, TICK_THRESHOLD

# === 设置 snapshot 根目录（只需改日期）
SNAPSHOT_FOLDER = "/data1/parsed_data/share/20250430_A"  # 改这里即可

# === 遍历该日期下所有 snapshot.csv 文件 ===
for filename in os.listdir(SNAPSHOT_FOLDER):
    if not filename.endswith("_snapshot.csv"):
        continue

    snapshot_path = os.path.join(SNAPSHOT_FOLDER, filename)
    code = filename.replace("_snapshot.csv", "")

    print(f"\n>>> 正在回测 股票: {code}")
    output_dir = os.path.join(BACKTEST_OUTPUT_SHARE, f"{os.path.basename(SNAPSHOT_FOLDER)}_{code}")
    os.makedirs(output_dir, exist_ok=True)

    try:
        backtest_model(
            snapshot_csv_path=snapshot_path,
            model_path=MODEL_PATH_SHARE,
            feature_cols=None,  # 自动加载特征列
            preprocess_fn=preprocess_data,
            base_feature_fn=add_base_features_share,
            rolling_feature_fn=add_rolling_features_share,
            label_fn=generate_label_share,
            horizon=FUTURE_SECONDS,
            threshold=TICK_THRESHOLD,
            output_dir=output_dir
        )
    except Exception as e:
        print(f"[错误] 回测失败: {code}, 原因: {str(e)}")