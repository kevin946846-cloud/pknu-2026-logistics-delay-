"""비교 모델 정의.

1) RuleBaseline : 학습 기간의 (판매자 권역 → 고객 주) 지연율을 그대로 점수로 사용 — '현행 경험칙' 대용
2) LogisticRegression : 해석 가능한 선형 기준선
3) RandomForest : 비선형 기준선
4) LightGBM : 주력 모델 (범주형 직접 처리, 결측 허용). 반복 수는 롤링 CV로 선택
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
            n_estimators=300, min_samples_leaf=10, class_weight="balanced_subsample",
            n_jobs=-1, random_state=config.SEED)),
    ])


# v0.1 파라미터 (조기 종료 사용 시 분포 변화 때문에 20~37회에서 멈췄음) — 비교용으로 유지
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


# ---------------------------------------------------------------------------
# v0.2: 롤링 검증용 fit 함수 (조기 종료 대신 CV로 반복 수를 고정 → 분포 변화에 덜 민감)
# ---------------------------------------------------------------------------
LGB_REG_PARAMS = dict(
    objective="binary",
    learning_rate=0.02,
    num_leaves=15,
    min_child_samples=80,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.6,
    reg_lambda=5.0,
    cat_smooth=30,
    min_data_per_group=50,
    random_state=config.SEED,
    verbose=-1,
)


def lgb_fitter(n_estimators, params=None):
    params = {**(params or LGB_REG_PARAMS), "n_estimators": n_estimators}

    def fit(X, y):
        m = lgb.LGBMClassifier(**params).fit(X, y)
        m.best_iter_ = n_estimators
        return m
    return fit


def sk_fitter(factory, num, cat):
    def fit(X, y):
        return factory(num, cat).fit(X, y)
    return fit


def rule_fitter():
    def fit(X, y):
        return RuleBaseline().fit(X, y)
    return fit


def lgb_for(scenario, seed=None):
    """시나리오별 최종 LightGBM 설정 (config.LGB_SETTINGS)."""
    st = config.LGB_SETTINGS[scenario]
    params = {**LGB_REG_PARAMS, **st["params"]}
    if seed is not None:
        params["random_state"] = seed
    return lgb_fitter(st["n_estimators"], params)
