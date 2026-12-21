"""scikit-learn 对照通道。

以加工记录为样本、人工测量的磨损量 VB 为标签：LinearRegression/SVR
做磨损量拟合，LogisticRegression 做换刀判别，与机理定额核算互为参照。

本通道的定位是批量对照评估：每次请求重新用库内全部带标签记录拟合，
输出 R²、MAE 与交叉验证准确率，供 /api/ml-compare 与机理模型横向比较。
不提供单点在线推理接口，也不持久化模型——演示库样本量不足以支撑
稳定的逐次预测，避免给出一个看似可用实则无依据的推断值。
"""
import numpy as np


def train_baselines(db):
    from ..models import MachiningRecord
    rows = db.query(MachiningRecord).filter(MachiningRecord.wear_vb.isnot(None)).all()
    if len(rows) < 8:
        return {"trained": False, "reason": f"含磨损标签的样本不足（{len(rows)} 条，需 ≥8 条）"}

    import pandas as pd
    # 清洗：四个工艺参数任一缺失的行没法进模型，直接丢弃
    df = pd.DataFrame([
        {"cutting_speed": r.cutting_speed, "feed_rate": r.feed_rate,
         "cutting_depth": r.cutting_depth, "duration_min": r.duration_min,
         "wear_vb": r.wear_vb} for r in rows
    ]).dropna(subset=["cutting_speed", "feed_rate", "cutting_depth", "duration_min"])
    if len(df) < 8:
        return {"trained": False, "reason": f"清洗后有效样本不足（{len(df)} 条，需 ≥8 条）"}

    from sklearn.linear_model import LinearRegression, LogisticRegression
    from sklearn.svm import SVR
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import cross_val_score
    from sklearn.metrics import r2_score, mean_absolute_error, accuracy_score

    X = df[["cutting_speed", "feed_rate", "cutting_depth", "duration_min"]].to_numpy()
    y = df["wear_vb"].to_numpy()
    y_cls = (y >= 0.3).astype(int)  # VB>=0.3mm → 建议换刀

    result = {"trained": True, "samples": len(df), "regression": {}, "classification": {}}
    for name, mdl in [("LinearRegression", LinearRegression()),
                      ("SVR", make_pipeline(StandardScaler(), SVR()))]:
        mdl.fit(X, y)
        pred = mdl.predict(X)
        result["regression"][name] = {"R2": round(float(r2_score(y, pred)), 4),
                                      "MAE": round(float(mean_absolute_error(y, pred)), 4)}
    if len(np.unique(y_cls)) > 1:
        min_cls = int(np.bincount(y_cls).min())
        if min_cls >= 2:
            cv = min(5, min_cls, len(df) // 2)
            clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
            scores = cross_val_score(clf, X, y_cls, cv=cv)
            result["classification"]["LogisticRegression"] = {"cv_accuracy": round(float(scores.mean()), 4)}
        else:
            result["classification"]["LogisticRegression"] = {
                "skipped": True,
                "reason": "单类样本不足 2 条，无法交叉验证",
            }
    return result
