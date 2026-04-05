import joblib
import numpy as np
import pandas as pd
from tqdm import tqdm
from config import MODEL_PATH_SHARE  # 默认模型路径

def predict_signal_share(
    df: pd.DataFrame,
    features: list,
    model=None,
    label_map: dict = {0: -1, 1: 0, 2: 1}
) -> pd.DataFrame:
    """
    [SHARE] 实盘模拟逐行预测，支持外部传入模型对象，默认从 config 加载。

    参数：
        df (pd.DataFrame): 输入特征 DataFrame
        features (list): 用于推理的特征列名
        model (object): 可选的已加载模型对象，默认从 config 路径加载
        label_map (dict): 类别 → 标签映射关系，默认 {-1, 0, 1}
    """
    print(">>> [SHARE][PREDICT] 开始逐行实时预测（带进度条）")

    # 若未传入模型，则从默认路径加载
    if model is None:
        model = joblib.load(MODEL_PATH_SHARE)

    # 特征数校验
    model_n_features = getattr(model, "n_features_in_", len(features))
    if model_n_features != len(features):
        raise ValueError(f"[SHARE][错误] 模型特征数 ≠ 输入特征数：model={model_n_features}, input={len(features)}")

    df = df.copy()
    df["signal"] = np.nan
    success_count = 0

    for i in tqdm(range(len(df)), desc="SHARE逐行推理", ncols=80, mininterval=0.5):
        row = df.iloc[i]
        X_row = pd.DataFrame([row[features]])

        if not X_row[features].notnull().all(axis=1).bool():
            continue  # 特征缺失，跳过

        try:
            pred_class = model.predict(X_row)[0]
            label = label_map.get(int(pred_class), np.nan)
            df.at[df.index[i], "signal"] = label
            success_count += 1
        except Exception as e:
            tqdm.write(f"[SHARE][预测失败] 第 {i} 行错误: {e}")
            continue

    print(f">>> [SHARE][PREDICT] 推理完成：共生成信号 {success_count} 条")
    return df