import sys
import os
import glob

# 控制是否跳过样本数量过少的参数组合
SKIP_IF_SAMPLE_TOO_SMALL = False

# 必须在导入 config 之前设置环境变量
if len(sys.argv) >= 2 and sys.argv[1].strip().lower() == "y":
    os.environ["IS_SERVER"] = "1"

import pandas as pd
from datetime import datetime, timedelta

# 项目路径配置
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from config import OUTPUT_PATH
from label_generator.lbv3 import generate_label_etf
from config import TOP20_ETF_LIST

# 控制是否仅加载 TOP20_ETF_LIST 中的 snapshot 文件（用于训练阶段）
ONLY_LOAD_TOP20 = True
SNAPSHOT_PATH = "/data1/parsed_data/ETF"
LABEL_OUTPUT_PATH = os.path.join(OUTPUT_PATH, "hx_csv")

os.makedirs(OUTPUT_PATH, exist_ok=True)
os.makedirs(LABEL_OUTPUT_PATH, exist_ok=True)

def load_snapshots_between(start_date, end_date, base_path=SNAPSHOT_PATH):
    all_data = []
    curr = start_date
    while curr <= end_date:
        date_str = curr.strftime("%Y%m%d") + "_A"
        folder = os.path.join(base_path, date_str)
        if os.path.isdir(folder):
            for file in os.listdir(folder):
                if file.endswith("snapshot.csv"):
                    if ONLY_LOAD_TOP20:
                        code = file.replace("_snapshot.csv", "")
                        code_short = code.split(".")[0]
                        if code_short.encode() not in TOP20_ETF_LIST:
                            continue
                    full_path = os.path.join(folder, file)
                    if not os.path.exists(full_path):
                        print(f"[缺失] 日期: {date_str}, 缺失文件: {full_path}")
                    try:
                        df = pd.read_csv(full_path, dtype={"SourceType": str}, low_memory=False)
                        if not df.empty:
                            if "DataTimeStamp" in df.columns:
                                df["DataTimeStamp"] = pd.to_datetime(df["DataTimeStamp"], errors="coerce")
                                bad_times = df[df["DataTimeStamp"].isna()]
                                if not bad_times.empty:
                                    print(f"[错误时间戳] 日期: {date_str}, 文件: {full_path}")
                                    print(bad_times[["SecurityID", "ExchangeID", "DataTimeStamp"]].head())
                                    raise ValueError(f"文件 {full_path} 含有非法时间戳")

                            if 'mid_price' in df.columns:
                                all_data.append(df)
                            elif 'BidPrice1' in df.columns or 'AskPrice1' in df.columns:
                                all_data.append(df)  # mid 构造交给 lbv3 中处理
                            else:
                                print(f"[跳过] 缺少 mid_price 或 Bid/Ask 字段: {full_path}")
                    except Exception as e:
                        print(f"[读取失败] 日期: {date_str}, 文件: {full_path}, 错误: {e}")
        curr += timedelta(days=1)
    if not all_data:
        raise RuntimeError("未加载到任何有效 snapshot 数据")
    merged_df = pd.concat(all_data, ignore_index=True)
    merged_df["DataTimeStamp"] = pd.to_datetime(merged_df["DataTimeStamp"], errors="coerce")
    bad_rows = merged_df[merged_df["DataTimeStamp"].isna()]
    if not bad_rows.empty:
        print("[错误] merged_df 中存在非法时间格式记录（已转为 NaT）")
        print(bad_rows[["SecurityID", "ExchangeID", "DataTimeStamp"]].head())
        raise ValueError("检测到非法时间格式，终止执行。")
    merged_df = merged_df.sort_values("DataTimeStamp").reset_index(drop=True)
    print(f"[完成] 合并 snapshot 行数: {len(merged_df)}")
    return merged_df

def search_all_params(merged_df, threshold_list, horizon_list):
    if merged_df.empty:
        print("[×] 合并后的标签为空，跳过参数搜索")
        return {}, pd.DataFrame()
    results = []
    labeled_map = {}
    for h in horizon_list:
        for t in threshold_list:
            try:
                labeled_df = merged_df[(merged_df["horizon"] == h) & (merged_df["threshold"] == t)]
                if labeled_df.empty:
                    print(f"[跳过] h={h}, t={t} 无数据")
                    continue
                labeled_df = labeled_df[labeled_df['target'].isin([0, 1])]
                total = len(labeled_df)
                print(f"[统计] h={h}, t={t} | 正样本: {labeled_df['target'].sum()} | 总样本: {total}")
                if SKIP_IF_SAMPLE_TOO_SMALL and total < 5000:
                    print(f"[跳过] h={h}, t={t} 样本不足: {total}")
                    continue
                pct_up = (labeled_df["target"] == 1).mean()
                pct_down = (labeled_df["target"] == 0).mean()
                imbalance = abs(pct_up - pct_down)
                score = abs(pct_up - 0.5) + abs(pct_down - 0.5)
                results.append({
                    "horizon": h, "threshold": t, "total": total,
                    "pct_up": round(pct_up, 4),
                    "pct_down": round(pct_down, 4),
                    "imbalance": round(imbalance, 4),
                    "score": round(score, 4)
                })
                labeled_map[(h, t)] = labeled_df
                t_clean = format(t, ".10g")
                print(f"[完成] h={h:<2}, t={t_clean:<7}, ↑={pct_up:.2%}, ↓={pct_down:.2%}, imbalance={imbalance:.4f}, score={score:.4f}")
            except Exception as e:
                print(f"[跳过] h={h}, t={t} 出错：{e}")
                continue
    result_df = pd.DataFrame(results)
    result_df.sort_values(by=["score", "imbalance", "horizon", "threshold"], inplace=True)
    result_df.to_csv(os.path.join(OUTPUT_PATH, "label_distribution_results.csv"), index=False)
    print("\n[✓] 所有组合评分已保存至 label_distribution_results.csv")

    return labeled_map, result_df

def save_selected_combinations(labeled_map, presets=None):
    for i in range(1, 4):
        while True:
            try:
                if presets and i <= len(presets):
                    h, t = presets[i - 1]
                    print(f"[✓] 自动使用第 {i} 个组合: h={h}, t={t}")
                else:
                    h = int(input(f"\n请输入第 {i} 个组合的 horizon：").strip())
                    t = float(input(f"请输入第 {i} 个组合的 threshold：").strip())

                if (h, t) not in labeled_map:
                    print(f"[无效组合] h={h}, t={t} 不存在于已搜索结果中，请重新输入")
                    if not presets:
                        continue
                    else:
                        break

                t_str = str(t).split(".")[1].rstrip("0")
                tag = f"h{int(h)}t{t_str}"

                print(f"[正在保存] h={h}, t={t} ...")
                df = labeled_map[(h, t)]
                df.to_csv(os.path.join(OUTPUT_PATH, f"labeled_ret_{tag}.csv"), index=False)

                exclude = [
                    "SecurityID", "ExchangeID", "DataTimeStamp",
                    "ret", "future_mid", "future_time",
                    "target", "future_ret", "label", "label_ret",
                    "horizon", "threshold"
                ]
                features = [col for col in df.columns if col not in exclude]
                with open(os.path.join(OUTPUT_PATH, f"feature_cols_h{int(h)}t{t_str}.txt"), "w") as f:
                    for feat in features:
                        f.write(f"{feat}\n")

                pd.DataFrame([{"horizon": h, "threshold": t}]).to_csv(
                    os.path.join(OUTPUT_PATH, f"horizon_threshold_{tag}.csv"), index=False)

                print(f"[✓] 第 {i} 个组合保存成功为 {tag}")
                break
            except Exception as e:
                print(f"[输入或保存出错] {e}，请重新输入。")
                if presets:
                    break

if __name__ == "__main__":
    # 判断是否为自动模式（命令行参数提供了日期）
    if len(sys.argv) >= 4:
        start_str = sys.argv[2]
        end_str = sys.argv[3]
        auto_mode = True
    else:
        print("请输入起始日期（格式 YYYY-MM-DD）")
        start_str = input("起始日期：").strip()
        print("请输入结束日期（格式 YYYY-MM-DD，可留空为单日）")
        end_str = input("结束日期：").strip() or start_str
        auto_mode = False

    start_date = datetime.strptime(start_str, "%Y-%m-%d").date()
    end_date = datetime.strptime(end_str, "%Y-%m-%d").date()

    curr = start_date
    while curr <= end_date:
        date_str = curr.strftime("%Y%m%d")
        tags = [f"h{h}t003" for h in [120, 150, 180]]
        all_exist = all(os.path.exists(os.path.join(LABEL_OUTPUT_PATH, f"labeled_{date_str}_{tag}.csv")) for tag in tags)
        if all_exist:
            print(f"[跳过] {date_str} 所有标签已存在")
            curr += timedelta(days=1)
            continue
        try:
            df = load_snapshots_between(curr, curr)
            t = 0.003
            for h in [120, 150, 180]:
                tag = f"h{h}t003"
                save_path = os.path.join(LABEL_OUTPUT_PATH, f"labeled_{date_str}_{tag}.csv")
                if os.path.exists(save_path):
                    print(f"[跳过] {date_str} {tag} 已存在")
                    continue
                try:
                    df_labeled = generate_label_etf(df.copy(), horizon=h, threshold=t)
                    df_labeled.to_csv(save_path, index=False)
                    print(f"[✓] 标签生成成功: {date_str} {tag}, 样本数={len(df_labeled)}")
                except Exception as e:
                    print(f"[×] 标签生成失败: {date_str} {tag}, 错误: {e}")
        except Exception as e:
            print(f"[×] 标签生成失败: {date_str}, 错误: {e}")
        curr += timedelta(days=1)

    all_csv_files = glob.glob(os.path.join(LABEL_OUTPUT_PATH, "labeled_*.csv"))
    if not all_csv_files:
        raise RuntimeError("未找到任何 daily labeled CSV 文件")

    df_list = []
    for f in all_csv_files:
        try:
            df_temp = pd.read_csv(f)
            # 校验 target 字段
            if "target" not in df_temp.columns:
                print(f"[跳过] {f} 缺少 target 字段，跳过该文件")
                continue
            # 提取日期，如 labeled_20250530_h15t003.csv
            basename = os.path.basename(f)
            parts = basename.split("_")
            if len(parts) >= 2:
                date_str = parts[1]
                trading_date = pd.to_datetime(date_str, format="%Y%m%d").date()
                df_temp["trading_date"] = trading_date
            df_list.append(df_temp)
        except Exception as e:
            print(f"[警告] 读取失败: {f}，原因：{e}")
    if not df_list:
        # 所有标签文件均无有效 target 字段，拼接前终止
        raise RuntimeError("所有标签文件均无有效数据或缺失 target，终止执行")
    merged_labeled_df = pd.concat(df_list, ignore_index=True)
    merged_labeled_df.to_csv(os.path.join(OUTPUT_PATH, "all_labeled_snapshot.csv"), index=False)
    print(f"[完成] 所有标签合并成功，总样本数: {len(merged_labeled_df)}")

    labeled_map, result_df = search_all_params(
        merged_labeled_df,
        threshold_list=[0.003],
        horizon_list=[120,150,180]
    )

    top3 = result_df.head(3)[["horizon", "threshold"]].values.tolist() if auto_mode else None
    save_selected_combinations(labeled_map, presets=top3)