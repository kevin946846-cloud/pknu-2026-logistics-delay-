"""랜드마킹 동적 예측 — 배송 중 주문 재평가의 고도화.

[3] van Houwelingen (2007), "Dynamic Prediction by Landmarking in Event History Analysis",
    Scandinavian Journal of Statistics 34(1):70-85.
    → 추적 도중의 여러 '랜드마크 시점'에서 아직 사건이 일어나지 않은 대상만 모아 그 시점의 공변량으로
      다시 학습한다. 여러 랜드마크를 하나로 쌓아 학습하는 'super model' 형태로 구현.

현재 방식(조건부 생존, S(τ)/S(e))은 판단 시점의 공변량으로만 갱신한다. 랜드마킹은 여기에
  * 경과 일수, 예정일까지 남은 일수 (주문별 진행 상황)
  * 랜드마크 시점의 고객 주(州) 운송 상태 (최근 운송일수·지연율·진행 중 지연 비율)
  * 조건부 생존 확률 자체 (스태킹)
를 더해, '그 시점 기준'으로 다시 판단한다.

누수 방지: 시점 T 에 학습할 때 스냅샷 L(<T)의 라벨은 T 이전에 확정된 것(예정일 < T)만 사용,
랜드마크 시점의 상태 피처는 L 이전에 결과가 확정된 주문만으로 계산.
"""
import numpy as np
import pandas as pd
from scipy.stats import norm

from .models import LGB_REG_PARAMS, lgb_fitter
from .realtime import _open_overdue, _window_stats, DAY
from .survival import late_threshold_days


def state_at(df, query_time: pd.Series, window_days=14):
    """임의 시각에서의 고객 주(州) 운송 상태 — 그 시각 이전에 확정된 결과만 사용."""
    q = query_time.values.astype("datetime64[ns]")
    purchase = df["order_purchase_timestamp"].values.astype("datetime64[ns]")
    carrier = df["order_delivered_carrier_date"].values.astype("datetime64[ns]")
    delivered = df["order_delivered_customer_date"].values.astype("datetime64[ns]")
    est = df["order_estimated_delivery_date"].values.astype("datetime64[ns]")
    late = df["is_late"].values.astype(float)
    transit = (delivered - carrier) / DAY
    out = pd.DataFrame(index=query_time.index,
                       columns=["lm_cs_transit_mean", "lm_cs_late_rate", "lm_cs_open_overdue_share"], dtype=float)
    q_state = df.loc[query_time.index, "customer_state"].values
    ev_state = df["customer_state"].values
    for st in np.unique(q_state):
        qi = np.flatnonzero(q_state == st)
        ei = np.flatnonzero(ev_state == st)
        w = _window_stats(delivered[ei], {"late": late[ei], "transit": transit[ei]}, q[qi], window_days)
        n = np.maximum(w["n"], 1)
        inflight, overdue = _open_overdue(purchase[ei], est[ei], delivered[ei], q[qi])
        out.iloc[qi, 0] = np.where(w["n"] > 0, w["transit"] / n, np.nan)
        out.iloc[qi, 1] = np.where(w["n"] > 0, w["late"] / n, np.nan)
        out.iloc[qi, 2] = overdue / np.maximum(inflight, 1)
    return out


def snapshot(df, XS, surv, decision_col, at):
    """시각 at 에 배송 중(판단 이후·미수령·예정일 미도래)인 주문의 랜드마크 피처."""
    at = pd.Timestamp(at)
    t = df[decision_col]
    open_ = (t < at) & (df["order_delivered_customer_date"] >= at) & (
        at.normalize() <= df["order_estimated_delivery_date"])
    idx = df.index[open_]
    if not len(idx):
        return pd.DataFrame()
    mu = surv.predict_mu(XS.loc[idx])
    sigma = surv.params["aft_loss_distribution_scale"]
    tau = late_threshold_days(df.loc[idx], decision_col)
    elapsed = ((at - t[idx]).dt.total_seconds() / 86400).clip(lower=0.05).values
    s_tau = 1 - norm.cdf((np.log(tau) - mu) / sigma)
    s_el = 1 - norm.cdf((np.log(elapsed) - mu) / sigma)
    F = XS.loc[idx].copy()
    F["lm_elapsed_days"] = elapsed
    F["lm_days_to_eta"] = tau - elapsed
    F["lm_elapsed_share"] = elapsed / np.maximum(tau, 0.05)
    F["lm_p_conditional"] = np.clip(s_tau / np.maximum(s_el, 1e-9), 0, 1)
    F["lm_p_decision"] = s_tau
    F = pd.concat([F, state_at(df, pd.Series(at, index=idx))], axis=1)
    F["lm_at"] = at
    return F


def fit_landmark_model(df, XS, surv, decision_col, T, n_landmarks=6, step_days=7):
    """T 이전 랜드마크(T−7일, T−14일, …)의 스냅샷을 쌓아 학습. 라벨은 T 이전에 확정된 것만."""
    T = pd.Timestamp(T)
    frames = []
    for k in range(1, n_landmarks + 1):
        F = snapshot(df, XS, surv, decision_col, T - pd.Timedelta(step_days * k, unit="D"))
        if len(F):
            settled = df.loc[F.index, "order_estimated_delivery_date"] < T.normalize()
            frames.append(F[settled.values])
    train = pd.concat(frames)
    y = df.loc[train.index, "is_late"].values
    cols = [c for c in train.columns if c != "lm_at"]
    model = lgb_fitter(200, {**LGB_REG_PARAMS, "min_child_samples": 50})(train[cols], y)
    model.lm_cols_ = cols
    model.n_snapshots_ = len(train)
    return model


def landmark_predict(model, F):
    return model.predict_proba(F[model.lm_cols_])[:, 1]
