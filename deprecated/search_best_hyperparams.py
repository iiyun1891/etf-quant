import pandas as pd
import sys
import os

# 添加项目根路径
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from label_generator import generate_label_etf

def load_all_snapshots(base_path="/data1/parsed_data/ETF"):
    all_data = []
    for root, dirs, files in os.walk(base_path):
        print(f"[目录] 正在扫描: {root}，文件数: {len(files)}")

        for file in files:
            if not file.endswith("snapshot.csv"):
                continue
            full_path = os.path.join(root, file)
            print(f"[候选文件] {full_path}")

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

    if not all_data:
        raise RuntimeError("未读取到任何有效 snapshot 文件")

    merged_df = pd.concat(all_data, ignore_index=True)
    print(f"[完成] 合并 snapshot 行数: {len(merged_df)}")
    return merged_df

def search_best_params(merged_df, threshold_list, horizon_list):
    results = []

    for h in horizon_list:
        for t in threshold_list:
            try:
                labeled_df = generate_label_etf(merged_df.copy(), horizon=h, threshold=t)
                if 'target' not in labeled_df.columns:
                    print(f"[跳过] h={h}, t={t} 未生成 target 列")
                    continue

                counts = labeled_df['target'].value_counts()
                total = counts.sum()
                pct_up = counts.get(1, 0) / total
                pct_down = counts.get(-1, 0) / total
                pct_neutral = counts.get(0, 0) / total

                # 失衡程度
                imbalance = abs(pct_up - pct_down) + abs(pct_up - pct_neutral) + abs(pct_down - pct_neutral)

                # 距离目标结构 (0.3, 0.4, 0.3) 的偏差打分
                score = abs(pct_up - 0.3) + abs(pct_neutral - 0.4) + abs(pct_down - 0.3)

                results.append({
                    "horizon": h,
                    "threshold": t,
                    "total": total,
                    "pct_up": round(pct_up, 4),
                    "pct_down": round(pct_down, 4),
                    "pct_neutral": round(pct_neutral, 4),
                    "imbalance": round(imbalance, 4),
                    "score": round(score, 4)
                })

                print(f"[完成] h={h:<2}, t={t:<.5f}, up={pct_up:.2%}, flat={pct_neutral:.2%}, down={pct_down:.2%}, imbalance={imbalance:.4f}, score={score:.4f}")
            except Exception as e:
                print(f"[跳过] h={h}, t={t} 出错：{e}")
                continue

    result_df = pd.DataFrame(results)
    if result_df.empty:
        raise RuntimeError("未生成任何有效标签结果")

    result_df = result_df[result_df["total"] > 5000]
    if result_df.empty:
        raise RuntimeError("所有有效组合样本量过少，请调整参数范围")

    result_df.sort_values(by=["score", "imbalance"], inplace=True)
    result_df.to_csv("label_distribution_results.csv", index=False)

    best_row = result_df.iloc[0]
    print("\n最佳参数组合:")
    print(best_row.to_string())
    best_row.to_frame().T.to_csv("best_horizon_threshold.csv", index=False)

    print("\n已保存所有参数组合分布至: label_distribution_results.csv")
    print("最佳参数已保存至: best_horizon_threshold.csv")

    return best_row

if __name__ == "__main__":
    merged_df = load_all_snapshots(base_path="/data1/parsed_data/ETF")
    best_params = search_best_params(
        merged_df,
        threshold_list=[0.00005, 0.0001, 0.0002, 0.0003, 0.0005, 0.0007, 0.001, 0.0015],
        horizon_list=[3, 5, 8, 10, 12, 15, 20]
    )