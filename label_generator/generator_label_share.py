import numpy as np

def generate_label_share(df, horizon=5, threshold=0.001, debug=True, drop_tail_na=True):
    """
    股票项目（SHARE）三分类标签生成器：
        1 → 涨幅 > +threshold
        0 → 横盘
       -1 → 跌幅 < -threshold

    参数:
        df: pd.DataFrame，必须包含 'mid' 字段（中间价格）
        horizon: int，预测未来 horizon 秒后的收益率
        threshold: float，收益率阈值，过滤盘口抖动
        debug: bool，是否打印标签分布
        drop_tail_na: bool，是否删除尾部无标签的样本（常用于训练）

    返回:
        df: 新增 target 列的副本 DataFrame
    """
    df = df.copy()

    if "mid" not in df.columns:
        raise ValueError("[错误] 缺少 mid 字段，无法生成标签！")

    if df["mid"].isna().any():
        print("[警告] mid 字段存在 NaN，未来收益计算可能异常")

    # 收益率计算（未来 mid 相对当前 mid 的涨跌幅）
    future_price = df["mid"].shift(-horizon)
    future_return = (future_price - df["mid"]) / (df["mid"] + 1e-9)

    # 标签赋值
    df["target"] = np.select(
        condlist=[future_return > threshold, future_return < -threshold],
        choicelist=[1, -1],
        default=0
    )

    # 可选：去除尾部 horizon 行（未来值缺失）
    if drop_tail_na:
        df = df.iloc[:-horizon]

    # Debug 显示标签分布
    if debug:
        print(f"[标签分布] horizon={horizon}, threshold={threshold}")
        print(df["target"].value_counts(dropna=False))
        print(df["target"].value_counts(normalize=True))

    return df