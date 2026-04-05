# sbv2.py - 搜索最佳参数并手动选择3组进行保存（适配 0/1 标签结构）
import sys
import os

# 必须在导入 config 之前设置环境变量
if len(sys.argv) >= 2 and sys.argv[1].strip().lower() == "y":
    os.environ["IS_SERVER"] = "1"

import pandas as pd
from datetime import datetime, timedelta

# 项目路径配置
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from config import OUTPUT_PATH
from label_generator.lbv2 import generate_label_etf

os.makedirs(OUTPUT_PATH, exist_ok=True)

def load_snapshots_between(start_date, end_date, base_path="/data1/parsed_data/ETF"):
    all_data = []
    curr = start_date
    while curr <= end_date:
        date_str = curr.strftime("%Y%m%d") + "_A"
        folder = os.path.join(base_path, date_str)
        if os.path.isdir(folder):
            for file in os.listdir(folder):
                if file.endswith("snapshot.csv"):
                    full_path = os.path.join(folder, file)
                    try:
                        df = pd.read_csv(full_path)
                        if not df.empty:
                            if 'mid_price' in df.columns and 'mid' in df.columns:
                                all_data.append(df)
                            elif 'LastPrice' in df.columns:
                                df['mid_price'] = df['LastPrice']
                                df['mid'] = df['LastPrice']
                                all_data.append(df)
                            else:
                                print(f"[跳过] 缺少 mid 或 LastPrice 字段: {full_path}")
                    except Exception as e:
                        print(f"[读取失败] {full_path}: {e}")
        curr += timedelta(days=1)
    if not all_data:
        raise RuntimeError("未加载到任何有效 snapshot 数据")
    merged_df = pd.concat(all_data, ignore_index=True)
    print(f"[完成] 合并 snapshot 行数: {len(merged_df)}")
    return merged_df

def search_all_params(merged_df, threshold_list, horizon_list):
    results = []
    labeled_map = {}
    for h in horizon_list:
        for t in threshold_list:
            try:
                labeled_df = generate_label_etf(merged_df.copy(), horizon=h, threshold=t)
                labeled_df = labeled_df[labeled_df['target'].isin([0, 1])]
                total = len(labeled_df)
                if total < 5000:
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
                #强制使用整数模式
                #tag = f"h{h}t{t_str}"
                tag = f"h{int(h)}t{t_str}"

                print(f"[正在保存] h={h}, t={t} ...")
                df = labeled_map[(h, t)]
                df.to_csv(os.path.join(OUTPUT_PATH, f"labeled_data_{tag}.csv"), index=False)

                exclude = ["SecurityID", "ExchangeID", "DataTimeStamp", "target"]
                features = [col for col in df.columns if col not in exclude]
                with open(os.path.join(OUTPUT_PATH, f"feature_cols_{tag}.txt"), "w") as f:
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

    merged_df = load_snapshots_between(start_date, end_date)
    labeled_map, result_df = search_all_params(
        merged_df,
        threshold_list=[0.0005, 0.0007, 0.001, 0.0015, 0.002, 0.0025],
        horizon_list=[4, 5, 6]
    )

    top3 = result_df.head(3)[["horizon", "threshold"]].values.tolist() if auto_mode else None
    save_selected_combinations(labeled_map, presets=top3)

