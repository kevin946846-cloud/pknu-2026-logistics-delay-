"""비교 모델 정의.

1) RuleBaseline : 학습 기간의 (판매자 권역 → 고객 주) 지연율을 그대로 점수로 사용 — '현행 경험칙' 대용
2) LogisticRegression : 해석 가능한 선형 기준선
3) RandomForest : 비선형 기준선
4) LightGBM : 주력 모델 (범주형 직접 처리, 결측 허용)
"""
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config


class RuleBaseline:
    """경로(판매자 권역→고객 주)별 과거 지연율. 표본이 적으면 전체 평균으로 수축."""

    def __init__(self, smoothing: float = 20.0):
        self.smoothing = smoothing

    def _key(self, X):
        return X["seller_region_main"].astype(str) + "->" + X["customer_state"].astype(str)

    def fit(self, X, y):
        key = self._key(X)
        self.prior_ = float(np.mean(y))
        stats = pd.DataFrame({"k": key.values, "y": np.asarray(y)}).groupby("k")["y"].agg(["sum", "count"])
        self.table_ = (stats["sum"] + self.smoothing * self.prior_) / (stats["count"] + self.smoothing)
        return self

    def predict_proba(self, X):
        p = self._key(X).map(self.table_).fillna(self.prior_).astype(float).values
        return np.column_stack([1 - p, p])


def make_logreg(num_cols, cat_cols):
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20), cat_cols),
    ])
    return Pipeline([
        ("pre", pre),
        ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", C=0.5)),
    ])


def make_rf(num_cols, cat_cols):
    pre = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20), cat_cols),
    ])
    return Pipeline([
        ("pre", pre),
        ("clf", RandomForestClassifier(
            n_estimators=400, min_samples_leaf=10, class_weight="balanced_subsample",
            n_jobs=-1, random_state=config.SEED)),
    ])


LGB_PARAMS = dict(
    objective="binary",
    learning_rate=0.03,
    num_leaves=31,
    min_child_samples=40,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    cat_smooth=20,
    n_estimators=2000,
    random_state=config.SEED,
    verbose=-1,
)


def fit_lgb(X_tr, y_tr, X_va, y_va):
    model = lgb.LGBMClassifier(**LGB_PARAMS)
    model.fit(
        X_tr, y_tr,
        eval_set=[(X_va, y_va)],
        eval_metric="average_precision",
        callbacks=[lgb.early_stopping(100, verbose=False)],
    )
    return model
