# extract_etf_limitup.py
import os
import shutil
import sys
import pandas as pd
from datetime import datetime, timedelta
from config import ETF_CODE_CSV_PATH, LIMIT_UP_SAVE_PATH
from hxv1 import 华鑫原始数据合并_上海, 华鑫原始数据合并_深圳

# ========== 工具函数：生成日期列表 ==========
def generate_date_range(start_str, end_str=None):
    start_date = datetime.strptime(start_str, "%Y-%m-%d")
    end_date = datetime.strptime(end_str, "%Y-%m-%d") if end_str else start_date
    delta = (end_date - start_date).days
    return [(start_date + timedelta(days=i)).strftime("%Y-%m-%d") for i in range(delta + 1)]

# ========== 主程序入口 ==========
if __name__ == '__main__':
    if len(sys.argv) >= 2:
        start_str = sys.argv[1]
        end_str = sys.argv[2] if len(sys.argv) >= 3 else ""
        print(f"[📥] 接收到命令行参数: {start_str} ~ {end_str or start_str}")
    else:
        start_str = input("请输入开始日期 (格式: YYYY-MM-DD)：").strip()
        end_str = input("请输入结束日期 (可留空表示只处理一天)：").strip()

    try:
        date_list = generate_date_range(start_str, end_str if end_str else None)
    except ValueError:
        print(" ✕ 日期格式错误，应为 YYYY-MM-DD")
        exit(1)

    for date_str in date_list:
        print(f"\n📅 正在处理日期：{date_str}")
        the_date = datetime.strptime(date_str, "%Y-%m-%d").date()

        # === 构建所需CSV路径 ===
        etf_csv_exists = os.path.exists(ETF_CODE_CSV_PATH)
        limit_up_csv_path = os.path.join(LIMIT_UP_SAVE_PATH, f"涨停股票池_{the_date.strftime('%Y-%m-%d')}.csv")
        limit_up_csv_exists = os.path.exists(limit_up_csv_path)

        if not etf_csv_exists or not limit_up_csv_exists:
            print("\n[错误] 缺少必要投资标的文件：")
            if not etf_csv_exists:
                print(f" - 缺失 ETF 列表文件: {ETF_CODE_CSV_PATH}")
            if not limit_up_csv_exists:
                print(f" - 缺失 涨停股票列表文件: {limit_up_csv_path}")
            print("跳过当前日期。")
            continue

        # === 路径配置 ===
        base_path = f'/data1/clean_data/{the_date.strftime("%Y%m%d")}_A'
        stock_output_folder = os.path.join(base_path, '合并后')
        stock_backup_folder = os.path.join(base_path, '合并后(股票)')
        etf_output_folder = os.path.join(base_path, '合并后(ETF)')
        limit_up_output_folder = os.path.join(base_path, '合并后(涨停股票)')

        # === 重命名已有股票合并结果为备份 ===
        if os.path.exists(stock_output_folder):
            if os.path.exists(stock_backup_folder):
                print(f"已存在旧备份：{stock_backup_folder}，将其删除")
                shutil.rmtree(stock_backup_folder)
            print(f"重命名已有合并结果为：{stock_backup_folder}")
            os.rename(stock_output_folder, stock_backup_folder)

        os.makedirs(etf_output_folder, exist_ok=True)
        os.makedirs(limit_up_output_folder, exist_ok=True)

        # === 加载 ETF 列表 ===
        df_etf = pd.read_csv(ETF_CODE_CSV_PATH, encoding='utf-8')
        etf_codes = df_etf.iloc[:, 0].astype(str).str.strip().tolist()

        # === 合并 ETF 文件 ===
        level1_dir = os.path.join(base_path, 'level1')
        shanghai_dir = os.path.join(base_path, '上海level2')
        shenzhen_dir = os.path.join(base_path, '深圳委托')

        for code in etf_codes:
            print(f"正在处理ETF：{code}")
            level1_file = os.path.join(level1_dir, f"{code}.txt")
            shanghai_file = os.path.join(shanghai_dir, f"{code}.txt")
            shenzhen_file = os.path.join(shenzhen_dir, f"{code}.txt")
            etf_output_file = os.path.join(etf_output_folder, f"lv2_{code}.txt")

            try:
                if os.path.exists(level1_file) and os.path.exists(shanghai_file):
                    华鑫原始数据合并_上海(code, the_date)
                    shutil.move(os.path.join(base_path, '合并后', f"lv2_{code}.txt"), etf_output_file)
                elif os.path.exists(level1_file) and os.path.exists(shenzhen_file):
                    华鑫原始数据合并_深圳(code, the_date)
                    shutil.move(os.path.join(base_path, '合并后', f"lv2_{code}.txt"), etf_output_file)
                else:
                    print(f"缺少 level1 + 上海/深圳数据，跳过ETF：{code}")
            except Exception as e:
                print(f"✕ 合并失败：{code}，原因：{e}")

        # === 涨停股票处理 ===
        print("\n>>> 开始处理涨停股票 >>>")
        df_limit_up = pd.read_csv(limit_up_csv_path)
        limit_up_codes = df_limit_up['code'].astype(str).str.strip().tolist()

        for code in limit_up_codes:
            short_code = code.split('.')[0]
            src = os.path.join(stock_backup_folder, f"lv2_{short_code}.txt")
            dst = os.path.join(limit_up_output_folder, f"lv2_{short_code}.txt")
            if os.path.exists(src):
                shutil.copy2(src, dst)
                print(f"✓ 成功复制：{short_code}")
            else:
                print(f"! 未找到原文件：{src}")

        if os.path.exists(stock_output_folder):
            try:
                shutil.rmtree(stock_output_folder)
                print("已删除临时文件夹：合并后/")
            except Exception as e:
                print(f"✕ 删除失败：{e}")

        print(f"\n 日期 {date_str} 所有 ETF 合并 + 涨停股票复制完成")

    print("\n 所有日期处理完成。")
