def evaluate_etf(df):
    print("[ETF] 评估结果")

    if 'label' not in df.columns:
        print("[ETF] 无真实标签，无法计算准确率，仅展示信号分布")
        print(df['signal'].value_counts())
        return

    acc = (df['signal'] == df['label']).mean()
    print(f'[ETF] 预测准确率: {acc:.4f}')