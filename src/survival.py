"""중도절단(censoring)을 반영한 배송 소요시간 모델 (XGBoost AFT).

왜 필요한가
-----------
분류 모델은 시점 T 에 '결과가 확정된 주문'(예정일이 지난 주문)만 학습할 수 있어서, 정체를 가장 잘
보여 주는 최근 2~4주 주문을 버리게 된다 (3/1 기준 학습 표본 5,619건, 워밍업 1/1~1/7 제외. 대부분 1월 주문).

생존분석은 배송 중인 주문도 학습에 쓴다:
  * T 이전에 수령 완료   → 소요시간 d 를 정확히 앎            : 구간 [d, d]
  * T 시점에 아직 배송 중 → 소요시간이 (T − 판단 시점) 보다 김 : 구간 [T − t, ∞)
"주문 후 12일째인데 아직 안 왔다"는 사실이 그대로 학습 신호가 되므로, 라벨 확정 지연 없이
현재 운송 상황을 반영할 수 있다. 선택 편향도 없다 (T 이전 판단 주문을 결과와 무관하게 모두 사용).

예측
----
판단 시점 t 로부터의 소요시간 D 에 대해 log D ~ μ(x) + σ·ε,  ε ~ Normal(0,1).
지연 ⇔ 수령 날짜 > 예정일 ⇔ D ≥ τ,  τ = (예정일 + 1일 − t)  →  P(지연) = 1 − Φ((ln τ − μ)/σ)
"""
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import norm

from . import config

DEFAULT_PARAMS = dict(
    objective="survival:aft",
    eval_metric="aft-nloglik",
    aft_loss_distribution="normal",
    aft_loss_distribution_scale=0.6,
    tree_method="hist",
    learning_rate=0.05,
    max_depth=4,
    min_child_weight=20,
    subsample=0.8,
    colsample_bytree=0.7,
    reg_lambda=5.0,
    seed=config.SEED,
)
MIN_DAYS = 0.05


def survival_targets(df, decision_col, T, sample="censored"):
    """시점 T 에서 학습 가능한 주문과 구간 라벨 (lower, upper) [일].

    sample (중도절단 효과 분리 실험용)
      censored       : T 이전 판단 주문 전체, 배송 중이면 중도절단 (채택)
      delivered_only : T 이전에 수령 완료된 주문만 (빠른 배송 위주 → 편향)
      settled        : 분류 모델과 같은 표본 (예정일이 지난 주문), 미수령 지연 주문만 중도절단
    """
    T = pd.Timestamp(T)
    t = df[decision_col]
    use = (t < T) & (df["order_purchase_timestamp"] >= config.WARMUP_END)
    delivered = df["order_delivered_customer_date"]
    done = delivered < T
    if sample == "delivered_only":
        use &= done
    elif sample == "settled":
        use &= df["order_estimated_delivery_date"] < T.normalize()
    elif sample == "known":  # K = 완료 또는 기한 경과 (사전 등록 정의, docs/correction_olist_known.md)
        use &= done | (df["order_estimated_delivery_date"] < T.normalize())
    elif sample != "censored":
        raise ValueError(sample)
    dur = (delivered - t).dt.total_seconds() / 86400
    elapsed = (T - t).dt.total_seconds() / 86400
    lower = np.where(done, dur, elapsed).clip(MIN_DAYS)
    upper = np.where(done, dur.clip(lower=MIN_DAYS), np.inf)
    return use.values, lower, upper, done.values


def late_threshold_days(df, decision_col):
    tau = (df["order_estimated_delivery_date"] + pd.Timedelta(1, unit="D") - df[decision_col]).dt.total_seconds() / 86400
    return tau.clip(lower=MIN_DAYS).values


class SurvivalDelayModel:
    def __init__(self, decision_col, n_rounds=300, params=None, sample="censored", monotone=None,
                 recency_half_life=None):
        self.decision_col = decision_col
        self.sample = sample
        # 최근 관측 가중: 판단 시각이 T 로부터 h 일 전이면 가중치 0.5^(h / 반감기). None 이면 균등
        self.recency_half_life = recency_half_life
        self.monotone = monotone or {}  # {피처: +1/-1}, +1 = 값이 클수록 소요시간 증가
        self.n_rounds = n_rounds
        self.params = {**DEFAULT_PARAMS, **(params or {})}

    def _align_categories(self, X):
        """학습 때의 범주 목록으로 맞춘다. 처음 보는 범주(예: 새 지역의 판매자)는 결측으로 처리."""
        if not getattr(self, "cat_levels_", None):
            return X
        X = X.copy()
        for c, levels in self.cat_levels_.items():
            X[c] = pd.Categorical(X[c].astype(object), categories=levels)
        return X

    def fit(self, df, X, T):
        self.cat_levels_ = {c: X[c].cat.categories for c in X.columns if isinstance(X[c].dtype, pd.CategoricalDtype)}
        use, lo, hi, done = survival_targets(df, self.decision_col, T, self.sample)
        d = xgb.DMatrix(X[use], enable_categorical=True)
        d.set_float_info("label_lower_bound", lo[use])
        d.set_float_info("label_upper_bound", hi[use])
        if self.recency_half_life:
            age = (pd.Timestamp(T) - df.loc[use, self.decision_col]).dt.total_seconds().values / 86400
            d.set_weight(np.power(0.5, np.clip(age, 0, None) / self.recency_half_life))
        params = dict(self.params)
        if self.monotone:
            params["monotone_constraints"] = "(" + ",".join(str(self.monotone.get(c, 0)) for c in X.columns) + ")"
        self.booster_ = xgb.train(params, d, num_boost_round=self.n_rounds)
        self.feature_names_ = list(X.columns)
        self.n_train_, self.n_censored_ = int(use.sum()), int((use & ~done).sum())
        return self

    def predict_mu(self, X):
        return self.booster_.predict(xgb.DMatrix(self._align_categories(X), enable_categorical=True),
                                     output_margin=True)

    def predict_late_proba(self, df, X, extra_days=0):
        """extra_days>0 이면 'extra_days 일 이상 지연' 확률 (재학습 없이 임계만 이동)."""
        mu = self.predict_mu(X)
        tau = late_threshold_days(df.loc[X.index], self.decision_col) + extra_days
        sigma = self.params["aft_loss_distribution_scale"]
        return 1 - norm.cdf((np.log(tau) - mu) / sigma)
