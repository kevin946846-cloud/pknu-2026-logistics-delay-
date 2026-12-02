"""운영용 단일 진입점: DelayRiskModel.

    model = DelayRiskModel("B").fit(orders, as_of="2018-03-12")
    scores = model.predict(orders, model.orders_decided_on(orders))   # 그날 인계된 주문
    open_ = model.predict_in_transit(orders, as_of="2018-03-14")       # 배송 중 주문 재평가
    model.save("models/B_2018-03-12.joblib"); DelayRiskModel.load(...)

입력 `orders` 는 대회 데이터와 같은 컬럼의 DataFrame. 아직 인계·수령되지 않은 주문은
해당 시각을 비워 두면 된다 (내부에서 '먼 미래'로 채워 '아직 일어나지 않음'으로 처리).
  * 학습 시: 미수령 주문은 생존 모델에서 중도절단, 분류 모델에서는 예정일이 지났을 때만 '지연'으로 확정
  * 실시간 피처: 미수령 주문은 '진행 중'으로, 예정일이 지났으면 '진행 중 지연'으로 집계
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import norm

from . import config
from .data import add_label
from .features import build_features, feature_lists
from .models import lgb_for
from .survival import SurvivalDelayModel, late_threshold_days
from .validation import train_mask_at

DRIFT = ("orders_prev_7d", "orders_prev_7d_to_customer_state")
LGB_SETS = {"A": dict(realtime=False, drop=DRIFT), "B": dict(realtime=True, drop=DRIFT)}
SURV_SET = dict(realtime=False, drop=DRIFT)
NOT_YET = pd.Timestamp("2100-01-01")  # 아직 일어나지 않은 사건의 자리표시
MODEL_VERSION = "0.8"  # 저장 파일 호환 버전. docs/model_card.md 와 같아야 함 (tests/test_boundaries.py 검사)


def prepare_orders(orders: pd.DataFrame) -> pd.DataFrame:
    """날짜 변환, 미발생 사건 자리표시, 라벨 계산."""
    df = orders.copy()
    for c in config.DATE_COLS:
        df[c] = pd.to_datetime(df[c])
    df["delivered_known"] = df["order_delivered_customer_date"].notna()
    df["carrier_known"] = df["order_delivered_carrier_date"].notna()
    df["order_delivered_customer_date"] = df["order_delivered_customer_date"].fillna(NOT_YET)
    df["order_delivered_carrier_date"] = df["order_delivered_carrier_date"].fillna(NOT_YET)
    # 입력 행 순서와 무관하게 같은 결과가 나오도록 (구매 시각, 주문 ID) 기준 안정 정렬
    df = df.sort_values(["order_purchase_timestamp", "order_id"], kind="mergesort").reset_index(drop=True)
    return add_label(df)


@dataclass
class DelayRiskModel:
    scenario: str
    as_of: pd.Timestamp | None = None
    lgb_: object = None
    surv_: SurvivalDelayModel | None = None
    cols_lgb_: list = field(default_factory=list)
    cols_surv_: list = field(default_factory=list)
    train_info_: dict = field(default_factory=dict)
    ref_lgb_: np.ndarray | None = None   # 학습 주문의 정렬된 점수 (백분위 순위의 기준 분포)
    ref_surv_: np.ndarray | None = None

    @property
    def decision_col(self):
        return config.DECISION_COL[self.scenario]

    # ------------------------------------------------------------------ 학습
    def _features(self, df):
        X = build_features(df, self.scenario, realtime=True)
        return X[self.cols_lgb_], X[self.cols_surv_]

    def fit(self, orders: pd.DataFrame, as_of):
        """as_of 시각까지 알 수 있는 정보만으로 학습 (그 이후 사건은 '아직 일어나지 않음'으로 가린다)."""
        self.as_of = pd.Timestamp(as_of)
        df = prepare_orders(mask_future(orders, self.as_of))
        nl, cl = feature_lists(self.scenario, **LGB_SETS[self.scenario])
        ns, cs = feature_lists(self.scenario, **SURV_SET)
        self.cols_lgb_, self.cols_surv_ = nl + cl, ns + cs
        XL, XS = self._features(df)
        tr = train_mask_at(df, self.as_of)
        if self.scenario == "B":  # B 는 '인계된 주문'이 대상 → 학습 시점까지 인계된 주문만
            tr &= df["order_delivered_carrier_date"] < self.as_of
        self.lgb_ = lgb_for(self.scenario)(XL[tr], df.loc[tr, "is_late"])
        self.surv_ = SurvivalDelayModel(self.decision_col, **config.SURVIVAL_SETTINGS[self.scenario]).fit(
            df, XS, self.as_of)
        # 백분위 순위의 기준 분포: 학습 시점 직전 14일 동안 판단 시점이 온 주문(라벨 확정 여부 무관)을 현재 모델로 채점.
        # 학습 주문 점수를 기준으로 쓰면 점수가 극단적이고, 정체기에 새 주문이 한꺼번에 위로 몰린다
        # (3월 B: 백분위 0.9 이상 비율이 하루 평균 22.9% → 최근 주문 기준 7.7%, outputs/review_percentile_rank.csv).
        t = df[self.decision_col]
        ref = ((t >= self.as_of - pd.Timedelta(config.RANK_REF_DAYS, unit="D")) & (t < self.as_of)
               & (df["order_purchase_timestamp"] >= config.WARMUP_END))
        self.ref_source_ = "최근 판단 주문"
        if ref.sum() < 200:   # 데이터가 적을 때(합성 데이터 등)는 학습 주문으로 대신
            ref, self.ref_source_ = tr, "학습 주문"
        self.ref_lgb_ = np.sort(self.lgb_.predict_proba(XL[ref])[:, 1])
        self.ref_surv_ = np.sort(self.surv_.predict_late_proba(df, XS[ref]))
        self.train_info_ = {"settled_labels": int(tr.sum()), "survival_rows": self.surv_.n_train_,
                            "in_transit_censored": self.surv_.n_censored_,
                            "base_rate_settled": float(df.loc[tr, "is_late"].mean()),
                            "rank_reference": f"{self.ref_source_} {int(ref.sum())}건"}
        return self

    # ------------------------------------------------------------------ 예측
    def orders_decided_on(self, orders, day=None):
        day = pd.Timestamp(day or self.as_of).normalize()
        t = pd.to_datetime(orders[self.decision_col])
        return orders.loc[(t >= day) & (t < day + pd.Timedelta(1, unit="D")), "order_id"]

    def predict(self, orders: pd.DataFrame, order_ids, reasons: bool = True) -> pd.DataFrame:
        """판단 시점(A 승인 / B 인계)에 있는 주문들을 채점.

        risk_rank_pct 는 두 모델 점수를 각각 '최근 14일 판단 주문 점수 분포 대비 백분위'로 바꾼 뒤 가중 평균한 값이다.
        같은 묶음의 다른 주문과 무관하므로 주문 한 건만 채점해도 순위가 나온다
        (3월 주별 평가: 묶음 내 순위와 AUC 동일, outputs/review_percentile_rank.csv)."""
        df = prepare_orders(mask_future(orders, self._query_cutoff(orders, order_ids),
                                        keep_ids=order_ids, keep_col=self.decision_col))
        q = df.index[df["order_id"].isin(set(order_ids))]
        if not len(q):
            raise ValueError("채점할 주문이 없습니다")
        XL, XS = self._features(df)
        p_lgb = self.lgb_.predict_proba(XL.loc[q])[:, 1]
        p_surv = self.surv_.predict_late_proba(df, XS.loc[q])
        mu = self.surv_.predict_mu(XS.loc[q])
        sigma = self.surv_.params["aft_loss_distribution_scale"]
        t0 = df.loc[q, self.decision_col]
        out = pd.DataFrame({
            "order_id": df.loc[q, "order_id"].values,
            "scenario": self.scenario,
            "risk_rank_pct": self.rank_pct(p_lgb, p_surv),
            "late_prob": p_surv,
            "lgb_prob": p_lgb,
            "estimated_delivery": df.loc[q, "order_estimated_delivery_date"].dt.date.values,
            "expected_delivery_median": (t0 + pd.to_timedelta(np.exp(mu), unit="D")).dt.date.values,
            "safe_eta_80pct": (t0 + pd.to_timedelta(np.exp(mu + norm.ppf(0.8) * sigma), unit="D")).dt.date.values,
        }, index=q)
        if reasons:
            out["top_reasons"] = self.explain(XS.loc[q])
        return out.sort_values("risk_rank_pct", ascending=False)

    def rank_pct(self, p_lgb, p_surv):
        w = config.ENSEMBLE_LGB_WEIGHT[self.scenario]
        return w * percentile_of(self.ref_lgb_, p_lgb) + (1 - w) * percentile_of(self.ref_surv_, p_surv)

    def predict_in_transit(self, orders: pd.DataFrame, as_of) -> pd.DataFrame:
        """as_of 시점에 아직 배송 중인 주문을 재평가: P(지연 | 지금까지 미수령) = S(τ) / S(경과시간).

        판단 시점 이후 '아직 안 왔다'는 정보로 위험을 갱신한다 (생존 모델의 조건부 생존확률).
        """
        as_of = pd.Timestamp(as_of)
        df = prepare_orders(mask_future(orders, as_of))
        t = df[self.decision_col]
        open_ = (t < as_of) & (df["order_delivered_customer_date"] >= as_of) & (df[self.decision_col] < NOT_YET)
        q = df.index[open_]
        if not len(q):
            return pd.DataFrame()
        _, XS = self._features(df)
        mu = self.surv_.predict_mu(XS.loc[q])
        sigma = self.surv_.params["aft_loss_distribution_scale"]
        tau = late_threshold_days(df.loc[q], self.decision_col)
        elapsed = ((as_of - t[q]).dt.total_seconds() / 86400).clip(lower=0.05).values
        s_tau = 1 - norm.cdf((np.log(tau) - mu) / sigma)
        s_el = 1 - norm.cdf((np.log(elapsed) - mu) / sigma)
        p_cond = np.where(elapsed >= tau, 1.0, s_tau / np.maximum(s_el, 1e-9))
        out = pd.DataFrame({
            "order_id": df.loc[q, "order_id"].values,
            "days_in_stage": elapsed.round(1),
            "days_to_eta": (tau - elapsed).round(1),
            "late_prob_at_decision": s_tau.round(3),
            "late_prob_now": np.clip(p_cond, 0, 1).round(3),
            "already_overdue": elapsed >= tau,
        }, index=q)
        return out.sort_values("late_prob_now", ascending=False)

    def explain(self, XS: pd.DataFrame, top: int = 3):
        from .watchlist import reason_text
        XS = self.surv_._align_categories(XS)
        contribs = self.surv_.booster_.predict(xgb.DMatrix(XS, enable_categorical=True), pred_contribs=True)[:, :-1]
        out = []
        for i, row in enumerate(contribs):
            idx = np.argsort(-row)[:top]
            out.append(" / ".join(reason_text(XS.columns[j], XS.iloc[i, j], row[j]) for j in idx if row[j] > 0))
        return out

    def _query_cutoff(self, orders, order_ids):
        """채점 대상의 가장 이른 판단 시각 — 그 이후 사건은 가린다 (예측 시 미래 정보 차단)."""
        t = pd.to_datetime(orders.loc[orders["order_id"].isin(set(order_ids)), self.decision_col])
        return t.min()

    # ------------------------------------------------------------------ 저장
    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"version": MODEL_VERSION, "model": self}, path)
        return path

    @staticmethod
    def load(path) -> "DelayRiskModel":
        obj = joblib.load(path)
        if obj.get("version") != MODEL_VERSION:
            raise ValueError(f"모델 버전 불일치: {obj.get('version')} != {MODEL_VERSION}")
        return obj["model"]


def percentile_of(ref_sorted, x):
    """정렬된 기준 점수 분포 대비 백분위 (0~1, 같은 값은 중간 순위)."""
    x = np.asarray(x, dtype=float)
    lo = np.searchsorted(ref_sorted, x, side="left")
    hi = np.searchsorted(ref_sorted, x, side="right")
    return (lo + hi) / 2 / len(ref_sorted)


def mask_future(orders: pd.DataFrame, cutoff, keep_ids=(), keep_col=None) -> pd.DataFrame:
    """cutoff 이후에 일어난 인계·수령은 '아직 모름'으로 지운다 (운영 시점 재현).
    keep_ids 주문의 keep_col(=자기 판단 시점, 예: B 의 인계 시각)은 채점에 필요하므로 남긴다."""
    cutoff = pd.Timestamp(cutoff)
    df = orders.copy()
    keep = df["order_id"].isin(set(keep_ids))
    for c in ["order_delivered_carrier_date", "order_delivered_customer_date"]:
        v = pd.to_datetime(df[c])
        masked = v.where(v < cutoff)
        if c == keep_col:
            masked = masked.where(~keep, v)
        df[c] = masked
    return df[pd.to_datetime(df["order_purchase_timestamp"]) < cutoff + pd.Timedelta(1, unit="D")]
