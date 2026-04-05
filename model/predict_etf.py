import joblib
import numpy as np
import pandas as pd
from tqdm import tqdm
from config import MODEL_PATH_ETF

def predict_signal_etf(
    df: pd.DataFrame,
    features: list,
    model=None,
    verbose=False
) -> pd.DataFrame:
    """
    [ETF] 二分类实盘逐行预测模块（0=下跌, 1=上涨）

    参数：
        df (pd.DataFrame): 特征数据
        features (list): 特征列
        model (object): 已加载模型对象（可选）
        verbose (bool): 是否显示 tqdm 进度条（默认 True）
    返回：
        pd.DataFrame: 包含 signal 列的原始 df
    """
    if verbose:
        print(">>> [ETF][PREDICT] 开始逐行实时预测（二分类）")

    if model is None:
        if verbose:
            print(f">>> [ETF][PREDICT] 正在加载模型: {MODEL_PATH_ETF}")
        model = joblib.load(MODEL_PATH_ETF)

    model_n_features = getattr(model, "n_features_in_", len(features))
    if model_n_features != len(features):
        raise ValueError(f"[错误] 模型特征数不一致: model={model_n_features}, input={len(features)}")

    model_feature_names = getattr(model, "feature_names_in_", None)
    if model_feature_names is not None:
        if list(model_feature_names) != list(features):
            raise ValueError("[错误] 模型特征顺序与输入特征顺序不一致！")

    df = df.copy()
    df["signal"] = np.nan
    success_count = 0

    grouped = df.groupby("SecurityID")

    for sec_id, df_sec in grouped:
        loop = range(len(df_sec))

        for i in loop:
            row = df_sec.iloc[i]
            X_row = pd.DataFrame([row[features]])

            if not X_row[features].notnull().all(axis=1).bool():
                continue

            try:
                pred_class = model.predict(X_row)[0]
                df.at[df_sec.index[i], "signal"] = int(pred_class)
                success_count += 1
            except Exception as e:
                if verbose:
                    print(f"[ETF][预测失败] SecurityID={sec_id} 第{i}行异常: {e}")
                continue

    if verbose:
        print(f">>> [ETF][PREDICT] 推理完成，共生成信号: {success_count} 条")
    return df
