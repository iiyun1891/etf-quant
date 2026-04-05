# bmv3.py - 回测脚本（自动推断模型 + 特征列 + 标签）

import sys
import os
import re
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import accuracy_score, confusion_matrix

# ===== 新增: 命令行参数解析，支持 debug_csv =====
import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--debug_csv", type=str, help="从实盘 debug 文件构建回测（real_move_analysis_xxx.csv）")
parser.add_argument("--model", type=str, help="指定模型文件进行回测")
args = parser.parse_args()

# ===== 新增: 交互式选择机制 =====
if not args.debug_csv and not args.model:
    print("请选择运行模式：")
    print("1. 实盘 debug 文件回测")
    print("2. 回测完整日内数据（指定起止日期）")
    mode = input("请输入选项编号（1 或 2）: ").strip()
    if mode == "1":
        args.debug_csv = input("请输入 debug 文件路径（如 real_move_analysis_h150t003.csv 或 predict_debug_h150t003.csv）: ").strip()
    elif mode == "2":
        pass  # 正常执行
    else:
        print("无效选项，程序终止")
        sys.exit(1)

# ===== TOP20 ETF 列表（仅回测这些标的）=====
TOP20_ETF_LIST = [
    b"159529",b"159509",b"159518",b"159329",b"159570",
    b"159567",b"159612",b"159632",b"159605",b"159561",
    b"159636",b"159655",b"159506",b"159323",b"159615",
    b"159659",b"159501",b"159660",b"159568",b"159607"
]

DEBUG_MODE = False

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from config import SH_Securities, SZ_Securities
from config import OUTPUT_PATH, PARSED_DATA_ETF_PATH
from deprecated.preprocess_old import preprocess_data
from feature_engineering.base_features_etf import add_base_features_etf
from feature_engineering.rolling_features_etf import add_rolling_features_etf
from label_generator.lbv3 import generate_label_etf

# ===== 新增: 支持通过交互选择 debug 文件 =====
# ===== 新增: 支持 --debug_csv 参数分析实盘 debug 文件 =====
if args.debug_csv:
    if not os.path.exists(args.debug_csv):
        print(f"[警告] debug 文件不存在: {args.debug_csv}，跳过该部分回测。")
    else:
        # 加载并分析 debug CSV（支持 real_move_analysis 或 predict_debug）
        df_debug = pd.read_csv(args.debug_csv)
        # 清洗缺失值
        df_debug = df_debug.dropna(subset=["true_direction"])
        # 自动识别标签字段名
        label_col = "true_direction" if "true_direction" in df_debug.columns else (
            "true_label" if "true_label" in df_debug.columns else None)
        if label_col is None:
            print(f"[错误] 找不到标签列 true_direction 或 true_label")
            sys.exit(1)
        df_debug = df_debug[df_debug[label_col].isin(["0", "1", 0, 1])]
        df_debug[label_col] = df_debug[label_col].astype(int)
        # 自动识别预测字段名
        if "predicted_signal" in df_debug.columns:
            df_debug["predicted"] = df_debug["predicted_signal"]
        elif "predicted" in df_debug.columns:
            df_debug["predicted"] = df_debug["predicted"]
        else:
            print(f"[错误] 找不到预测列 predicted 或 predicted_signal")
            sys.exit(1)
        df_debug["predicted"] = df_debug["predicted"].astype(int)
        df_debug["true_label"] = df_debug[label_col]
        from sklearn.metrics import confusion_matrix, accuracy_score

        acc = accuracy_score(df_debug["true_label"], df_debug["predicted"])
        tn, fp, fn, tp = confusion_matrix(df_debug["true_label"], df_debug["predicted"], labels=[0, 1]).ravel()
        precision_down = tn / (tn + fn) if (tn + fn) > 0 else 0
        precision_up = tp / (tp + fp) if (tp + fp) > 0 else 0

        summary_df = pd.DataFrame([{
            "数据来源": args.debug_csv,
            "总样本数": len(df_debug),
            "总准确率": round(acc, 4),
            "预测下跌总数": (df_debug["predicted"] == 0).sum(),
            "预测上涨总数": (df_debug["predicted"] == 1).sum(),
            "真实下跌数量": (df_debug["true_label"] == 0).sum(),
            "真实上涨数量": (df_debug["true_label"] == 1).sum(),
            "命中下跌数量": int(tn),
            "命中上涨数量": int(tp),
            "预测下跌准确率": round(precision_down, 4),
            "预测上涨准确率": round(precision_up, 4)
        }])
        # 新增: 预测字段列
        summary_df["预测字段"] = "predicted_signal" if "predicted_signal" in df_debug.columns else "predicted"
        os.makedirs(os.path.join(OUTPUT_PATH, "backtest"), exist_ok=True)
        out_csv = os.path.join(OUTPUT_PATH, "backtest", "debug_summary.csv")
        summary_df.to_csv(out_csv, index=False, encoding="utf-8-sig")
        print("\n===== 实盘 DEBUG 数据回测结果 =====")
        print(summary_df.to_string(index=False))
        print(f"\n结果已保存至: {out_csv}")
        sys.exit(0)

# ===== 自动识别模型列表 =====
model_list = sorted([f for f in os.listdir(OUTPUT_PATH) if f.startswith("model_h") and f.endswith(".pkl")])
pattern = re.compile(r"model_h(\d+)t(\d+)")

model_map = {}
print("可用模型列表：")
for i, fname in enumerate(model_list, 1):
    match = pattern.search(fname)
    if match:
        h = int(match.group(1))
        t_raw = match.group(2)
        t = float(f"0.{t_raw}")
        model_map[str(i)] = {"filename": fname, "h": h, "t": t}
        print(f" {i}. {fname} (HORIZON={h}, THRESHOLD={t})")

if not model_map:
    print("[错误] 未找到模型文件，程序终止")
    sys.exit(1)


# ===== 日期输入 =====
start_str = input("请输入回测开始日期（YYYY-MM-DD）：").strip()
end_str = input("请输入回测结束日期（可留空，默认单日）：").strip()

start_date = datetime.strptime(start_str, "%Y-%m-%d").date()
end_date = datetime.strptime(end_str, "%Y-%m-%d").date() if end_str else start_date
date_list = [(start_date + timedelta(days=i)).strftime("%Y%m%d") + "_A" for i in range((end_date - start_date).days + 1)]


# ===== 自动遍历所有模型 =====
for key in model_map:
    all_true = []
    all_pred = []
    total_pred_up = 0
    total_pred_down = 0
    total_hit_up = 0
    total_hit_down = 0
    selected = model_map[key]
    model_filename = selected["filename"]
    HORIZON = selected["h"]
    THRESHOLD = selected["t"]
    tag = model_filename.replace("model_", "").replace(".pkl", "")

    print(f"\n========== 开始回测模型：{model_filename} ==========")

    model_path = os.path.join(OUTPUT_PATH, model_filename)
    feature_path = os.path.join(OUTPUT_PATH, f"feature_cols_{tag}.txt")

    if not os.path.exists(feature_path):
        print(f"[错误] 未找到特征列文件: {feature_path}，跳过该模型")
        continue
    try:
        model = joblib.load(model_path)
    except Exception as e:
        print(f"[错误] 加载模型失败: {model_filename}, 错误: {e}，跳过该模型")
        continue
    with open(feature_path, "r") as f:
        feature_cols = [line.strip() for line in f if line.strip()]
    print(f">>> 加载模型: {model_filename}")
    print(f">>> 特征列共 {len(feature_cols)} 个")

    per_code_results = []
    # === 初始化详细信息列表 ===
    detailed_rows = []
    # ===== 回测主循环 =====
    total_samples = correct_samples = label_0_total = label_0_correct = label_1_total = label_1_correct = 0

    for date_str in date_list:
        date_folder = os.path.join(PARSED_DATA_ETF_PATH, date_str)
        if not os.path.exists(date_folder):
            print(f"[跳过] 目录不存在: {date_folder}")
            continue

        target_symbols = set(s.decode() + ".SZ" for s in TOP20_ETF_LIST if s.decode().isdigit())

        print(f"\n>>> 回测日期：{date_str}")
        for filename in os.listdir(date_folder):
            code = filename.replace("_snapshot.csv", "")
            if code not in target_symbols:
                continue
            if code.replace(".SZ", "").replace(".SH", "").encode() not in TOP20_ETF_LIST:
                continue

            if not filename.endswith("_snapshot.csv"):
                continue

            file_path = os.path.join(date_folder, filename)
            print(f"[回测] {code}...")

            try:
                df = pd.read_csv(file_path)
                if DEBUG_MODE:
                    print(f"[调试] 初始列名: {list(df.columns)}")
                    print(f"[调试] 数据前 3 行:\n{df.head(3)}")

                # 检查 DataTimeStamp 是否存在
                if "DataTimeStamp" not in df.columns:
                    print(f"[错误] 缺失 DataTimeStamp 列: {code}")
                    raise KeyError("DataTimeStamp 列不存在")

                datetimestamp_backup = df["DataTimeStamp"].copy()

                # 转换为 datetime
                df["DataTimeStamp"] = pd.to_datetime(df["DataTimeStamp"], errors="coerce")

                # 检查转换后结果
                if DEBUG_MODE:
                    print(f"[调试] DataTimeStamp 转换后前 3 行:\n{df['DataTimeStamp'].head(3)}")
                    print(f"[调试] DataTimeStamp NaN 占比: {df['DataTimeStamp'].isna().mean():.2%}")

                # 如果全为 NaT 尝试修复
                if df["DataTimeStamp"].isna().all():
                    print(f"[警告] 所有 DataTimeStamp 都无法解析: {code}")
                    if "datetimestamp_backup" in locals():
                        df["DataTimeStamp"] = pd.to_datetime(datetimestamp_backup, errors="coerce")
                        if DEBUG_MODE:
                            print(f"[修复] 使用 datetimestamp_backup 修复: {code}")
                    elif "UpdateTime" in df.columns:
                        dt_str = date_str[:4] + "-" + date_str[4:6] + "-" + date_str[6:8]
                        df["DataTimeStamp"] = pd.to_datetime(dt_str + " " + df["UpdateTime"], errors="coerce")
                        if DEBUG_MODE:
                            print(f"[修复] 使用 UpdateTime 构造 DataTimeStamp: {code}")
                    else:
                        raise ValueError("无法修复 DataTimeStamp，缺失备份与 UpdateTime")

                df = preprocess_data(df)
                # --- [补丁] 检查 preprocess_data 后 DataTimeStamp 是否丢失 ---
                if "DataTimeStamp" not in df.columns:
                    if "datetimestamp_backup" in locals():
                        df["DataTimeStamp"] = datetimestamp_backup
                        if DEBUG_MODE:
                            print(f"[补丁] preprocess_data 后恢复 DataTimeStamp: {code}")
                    else:
                        print(f"[错误] DataTimeStamp 丢失且无备份，跳过: {code}")
                        continue
                if DEBUG_MODE:
                    print(f"[调试] 预处理后列名: {list(df.columns)}")

                df = add_base_features_etf(df)

                # === 秒级聚合逻辑（保持与实盘/训练一致）===
                if "DataTimeStamp" not in df.columns:
                    if "UpdateTime" in df.columns:
                        # 补充缺失的日期列
                        if "TradingDay" in df.columns:
                            df["TradingDay"] = df["TradingDay"].astype(str)
                            dt_str = df["TradingDay"].str.slice(0, 10)
                        else:
                            dt_str = date_str[:4] + "-" + date_str[4:6] + "-" + date_str[6:8]
                        df["DataTimeStamp"] = pd.to_datetime(dt_str + " " + df["UpdateTime"], errors="coerce")
                        if DEBUG_MODE:
                            print(f"[兼容] 从 UpdateTime 构造 DataTimeStamp 字段: {code}")
                    else:
                        print(f"[跳过] 缺失 DataTimeStamp 和 UpdateTime 字段: {code}")
                        continue
                else:
                    df["DataTimeStamp"] = pd.to_datetime(df["DataTimeStamp"], errors="coerce")

                df["SecondStamp"] = df["DataTimeStamp"].dt.floor("S")

                if "SecurityID" not in df.columns:
                    print(f"[跳过] 缺失 SecurityID 字段: {code}")
                    continue

                # === 秒级聚合逻辑，保留时间列 ===
                num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
                agg_df = df.groupby(["SecurityID", "SecondStamp"], as_index=False)[num_cols].mean()
                agg_df["DataTimeStamp"] = agg_df["SecondStamp"]
                df = agg_df

                if "DataTimeStamp" not in df.columns:
                    if DEBUG_MODE:
                        print(f"[致命] DataTimeStamp 丢失位置定位（before rolling）: {code}")
                        print(f"[当前列]: {list(df.columns)}")
                    raise KeyError("DataTimeStamp 确实在 add_rolling_features_etf 前被干掉了")

                df = add_rolling_features_etf(df)
                # 回填 DataTimeStamp 字段，确保后续标签生成模块可用
                df["DataTimeStamp"] = df["SecondStamp"]
                # 确保 DataTimeStamp 排序，保证 horizon 逻辑生效
                df = df.sort_values("DataTimeStamp").reset_index(drop=True)

                # 新增补丁，确保 now_mid_price 和 future_mid_price 构造
                if "mid_price" in df.columns and "DataTimeStamp" in df.columns:
                    df = df.sort_values("DataTimeStamp").reset_index(drop=True)
                    df["now_mid_price"] = df["mid_price"]
                    df["future_mid_price"] = df["mid_price"].shift(-HORIZON)
                else:
                    raise ValueError("缺失 mid_price 或 DataTimeStamp，无法构造 now/future mid price")

                if "DataTimeStamp" not in df.columns:
                    if DEBUG_MODE:
                        print(f"[致命] DataTimeStamp 丢失位置定位（before label）: {code}")
                        print(f"[当前列]: {list(df.columns)}")
                    raise KeyError("DataTimeStamp 确实在 generate_label_etf 前被干掉了")

                df = generate_label_etf(df, horizon=HORIZON, threshold=THRESHOLD, debug=False)

                # === 修复标签生成逻辑 ===
                if "future_return" not in df.columns:
                    if "future_mid_price" in df.columns and "now_mid_price" in df.columns:
                        df["future_return"] = df["future_mid_price"] / df["now_mid_price"] - 1
                    else:
                        raise ValueError("缺失 future_mid_price 或 now_mid_price，无法计算 future_return")

                df["target"] = np.select(
                    [df["future_return"] >= THRESHOLD, df["future_return"] <= -THRESHOLD],
                    [1, 0],
                    default=np.nan
                )

                raw_count = len(df)
                up_count = (df["target"] == 1).sum()
                down_count = (df["target"] == 0).sum()
                flat_count = df["target"].isna().sum()
                if DEBUG_MODE:
                    print(f"[标签修复] 原始样本数: {raw_count}")
                    print(f"[标签修复] 真实上涨数: {up_count}, 下跌数: {down_count}, 震荡数: {flat_count}")

                df = df.dropna(subset=["target"])
                df["target"] = df["target"].astype(int)

                df = df.replace([np.inf, -np.inf], np.nan)
                df = df.dropna(subset=feature_cols + ["target"])
                # 缺失特征列校验
                missing_cols = set(feature_cols) - set(df.columns)
                if missing_cols:
                    print(f"[跳过] 缺失特征列: {missing_cols}")
                    continue

                if "DataTimeStamp" not in df.columns:
                    if DEBUG_MODE:
                        print(f"[致命] DataTimeStamp 丢失位置定位（before sort）: {code}")
                        print(f"[当前列]: {list(df.columns)}")
                    raise KeyError("DataTimeStamp 确实在 sort 前被干掉了")

                df = df.sort_values("DataTimeStamp").reset_index(drop=True)

                if df.empty:
                    print("[跳过] 无效数据")
                    continue

                pred = model.predict(df[feature_cols])
                true = df["target"]
                total = len(df)
                acc = accuracy_score(true, pred)

                # 保存每条预测的详细信息
                df_detail = df.copy()
                df_detail["predicted_signal"] = pred
                df_detail["true_label"] = true.values
                df_detail["SecurityID"] = code
                df_detail["Date"] = date_str

                detailed_rows.append(
                    df_detail[["Date", "SecurityID", "DataTimeStamp", "predicted_signal", "true_label", "future_return"] + feature_cols]
                )

                # 统计预测偏向和真实样本分布
                pred_up = int((pred == 1).sum())
                pred_down = int((pred == 0).sum())
                total_pred_up += pred_up
                total_pred_down += pred_down

                tn, fp, fn, tp = confusion_matrix(true, pred, labels=[0,1]).ravel()
                total_hit_down += tn
                total_hit_up += tp

                per_code_results.append({
                    "日期": date_str,
                    "代码": code,
                    "样本数": total,
                    "准确率": round(acc, 4),
                    "预测上涨数量": pred_up,
                    "预测下跌数量": pred_down,
                    "真实上涨样本": int((true == 1).sum()),
                    "真实下跌样本": int((true == 0).sum())
                })

                all_true.extend(true.tolist())
                all_pred.extend(pred.tolist())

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

    # ===== 精确率 / 召回率 / F1 分析与全面 summary_df 输出 =====
    if total_samples > 0:
        tn, fp, fn, tp = confusion_matrix(all_true, all_pred, labels=[0,1]).ravel()
        precision_up = tp / (tp + fp) if (tp + fp) > 0 else 0
        precision_down = tn / (tn + fn) if (tn + fn) > 0 else 0

        summary_df = pd.DataFrame([{
            "模型名称": model_filename,
            "模型标识": tag,
            "总样本数": total_samples,
            "总准确率": round(acc_total, 4),
            "真实下跌样本": label_0_total,
            "真实上涨样本": label_1_total,
            "预测下跌总数": total_pred_down,
            "预测上涨总数": total_pred_up,
            "命中下跌数量": int(total_hit_down),
            "命中上涨数量": int(total_hit_up),
            "预测下跌准确率": round(precision_down, 4),
            "预测上涨准确率": round(precision_up, 4)
        }])

        print("\n===== 分类性能评估 =====")
        print(f"混淆矩阵:")
        print(f"  TN={tn}, FP={fp}")
        print(f"  FN={fn}, TP={tp}")
        print(f"预测下跌准确率: {precision_down:.4f}")
        print(f"预测上涨准确率: {precision_up:.4f}")
    else:
        summary_df = pd.DataFrame([{
            "模型名称": model_filename,
            "模型标识": tag,
            "总样本数": total_samples,
            "总准确率": round(acc_total, 4),
            "真实下跌样本": label_0_total,
            "真实上涨样本": label_1_total,
            "预测下跌总数": total_pred_down,
            "预测上涨总数": total_pred_up,
            "命中下跌数量": 0,
            "命中上涨数量": 0,
            "预测下跌准确率": 0,
            "预测上涨准确率": 0
        }])

    print("\n回测完成，汇总结果如下：")
    print(summary_df.to_string(index=False))

    backtest_dir = os.path.join(OUTPUT_PATH, "backtest")
    os.makedirs(backtest_dir, exist_ok=True)

    output_csv = os.path.join(backtest_dir, f"{tag}_summary.csv")
    summary_df.to_csv(output_csv, index=False, encoding="utf-8-sig")
    print(f"\n结果已保存至: {output_csv}")

    # 保存每标的预测结果明细
    detail_csv = os.path.join(backtest_dir, f"{tag}_detail.csv")
    pd.DataFrame(per_code_results).to_csv(detail_csv, index=False, encoding="utf-8-sig")
    print(f"每标的预测结果已保存至: {detail_csv}")

    # === 保存每条预测的明细 ===
    if detailed_rows:
        df_all_detail = pd.concat(detailed_rows, ignore_index=True)
        detailed_output_csv = os.path.join(backtest_dir, f"{tag}_full_predictions.csv")
        df_all_detail.to_csv(detailed_output_csv, index=False, encoding="utf-8-sig")
        print(f"完整预测明细已保存至: {detailed_output_csv}")