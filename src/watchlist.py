"""운영 담당자용 일일 점검 리스트: 기준일 D 에 알 수 있는 정보만으로 학습·채점하고,
주문별 위험 순위·예상 수령일·권장 조치·위험 사유를 만든다."""
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import norm

from . import config
from .models import lgb_fitter
from .survival import SurvivalDelayModel, late_threshold_days
from .validation import rank_average, train_mask_at

FEATURE_KO = {
    "customer_state": "고객 지역", "customer_region": "고객 권역", "seller_state_main": "판매자 지역",
    "seller_region_main": "판매자 권역", "lane_region": "배송 경로", "category_main": "상품 분류",
    "distance_km": "판매자–고객 거리", "same_state": "같은 주 배송 여부", "same_region": "같은 권역 여부",
    "promised_days": "약속 배송 기간", "promised_busdays": "약속 영업일", "holidays_in_window": "기간 내 공휴일",
    "freight_value_total": "운임", "freight_ratio": "운임/상품가 비율", "price_total": "상품 금액",
    "product_weight_g_total": "총 무게", "weight_per_item": "개당 무게", "order_item_count": "상품 수",
    "seller_count": "판매자 수", "dim_sum_max": "최대 상품 크기", "approval_hours": "결제 승인 소요",
    "purchase_dow": "구매 요일", "purchase_hour": "구매 시각", "purchase_is_weekend": "주말 구매",
    "handover_days": "판매자 인계 소요", "remaining_days_at_handover": "인계 시점 남은 일수",
    "remaining_busdays_at_handover": "인계 시점 남은 영업일", "handover_share_of_window": "인계까지 쓴 기간 비율",
    "handover_dow": "인계 요일", "handover_hours_from_purchase": "구매→인계 시간",
}

ACTIONS = {
    "A": [(0.05, "최우선: 고객에게 수정 예정일 사전 안내 + 판매자 당일 출고 요청"),
          (0.10, "우선: 판매자 출고 확인, 인계 후 재평가"),
          (0.20, "관찰: 인계 시점 재평가 대상")],
    "B": [(0.05, "최우선: 운송사 우선 처리·추적 요청 + 고객 수정 예정일 안내"),
          (0.10, "우선: 고객 사전 안내"),
          (0.20, "관찰: 배송 추적")],
}


BINARY_KO = {
    ("same_state", 0): "다른 주(州)로 배송", ("same_state", 1): "같은 주 안 배송",
    ("same_region", 0): "다른 권역으로 배송", ("same_region", 1): "같은 권역 안 배송",
    ("purchase_is_weekend", 1): "주말 구매", ("category_missing", 1): "상품 분류 미상",
}


def _reason_text(name, value, contrib):
    effect = f"(+{np.expm1(contrib) * 100:.0f}% 소요)"
    try:
        key = (name, int(value))
    except (TypeError, ValueError):
        key = None
    if key in BINARY_KO:
        return f"{BINARY_KO[key]} {effect}"
    label = FEATURE_KO.get(name, name)
    if isinstance(value, (float, np.floating)):
        value = f"{value:.1f}" if abs(value) < 100 else f"{value:,.0f}"
    return f"{label}={value} {effect}"


def build_watchlist(df, X_lgb, X_surv, scenario, as_of, top_rate=0.20):
    """as_of 날짜에 판단 시점이 도래한 주문(A: 그날 승인, B: 그날 인계)을 채점."""
    D = pd.Timestamp(as_of).normalize()
    dcol = config.DECISION_COL[scenario]
    today = (df[dcol] >= D) & (df[dcol] < D + pd.Timedelta(days=1))
    if today.sum() == 0:
        raise ValueError(f"{as_of} 에 판단 대상 주문이 없습니다")
    cutoff = df.loc[today, dcol].min()  # 그날 첫 판단 시각 이전 정보만 사용

    tr = train_mask_at(df, cutoff)
    lgb = lgb_fitter(200)(X_lgb[tr], df.loc[tr, "is_late"])
    surv = SurvivalDelayModel(dcol, **config.SURVIVAL_SETTINGS[scenario]).fit(df, X_surv, cutoff)

    Xs = X_surv[today]
    p_lgb = lgb.predict_proba(X_lgb[today])[:, 1]
    p_surv = surv.predict_late_proba(df, Xs)
    mu = surv.predict_mu(Xs)
    sigma = surv.params["aft_loss_distribution_scale"]
    t0 = df.loc[today, dcol]
    out = pd.DataFrame({
        "order_id": df.loc[today, "order_id"],
        "customer_state": df.loc[today, "customer_state"],
        "seller_states": df.loc[today, "seller_states"],
        "estimated_delivery": df.loc[today, "order_estimated_delivery_date"].dt.date,
        "risk_rank_pct": rank_average(p_lgb, p_surv),
        "late_prob": p_surv.round(3),
        "expected_delivery_median": (t0 + pd.to_timedelta(np.exp(mu), unit="D")).dt.date,
        "safe_eta_80pct": (t0 + pd.to_timedelta(np.exp(mu + norm.ppf(0.8) * sigma), unit="D")).dt.date,
        "days_to_eta": np.round(late_threshold_days(df.loc[today], dcol) - 1, 1),
    }, index=Xs.index)

    contribs = surv.booster_.predict(xgb.DMatrix(Xs, enable_categorical=True), pred_contribs=True)[:, :-1]
    reasons = []
    for i, row in enumerate(contribs):
        top = np.argsort(-row)[:3]
        reasons.append(" / ".join(_reason_text(Xs.columns[j], Xs.iloc[i, j], row[j]) for j in top if row[j] > 0))
    out["top_reasons"] = reasons

    rank_desc = out["risk_rank_pct"].rank(ascending=False, pct=True)
    out["action"] = ""
    for thr, text in reversed(ACTIONS[scenario]):
        out.loc[rank_desc <= thr, "action"] = text
    out = out.sort_values("risk_rank_pct", ascending=False)
    out = out[rank_desc.loc[out.index] <= top_rate]
    summary = {
        "as_of": str(D.date()), "scenario": scenario, "orders_today": int(today.sum()),
        "listed": int(len(out)), "expected_late_today": float(p_surv.sum()),
        "train_settled_labels": int(tr.sum()), "train_survival_rows": surv.n_train_,
        "train_in_transit_censored": surv.n_censored_,
    }
    return out, summary


def stalled_handover_alerts(df, as_of, days=5):
    """기준일에 '승인 후 days 일이 지났는데 아직 인계되지 않은' 주문 (판매자 독촉 대상)."""
    D = pd.Timestamp(as_of).normalize()
    m = (df["order_approved_at"] < D - pd.Timedelta(days=days)) & (df["order_delivered_carrier_date"] >= D)
    out = df.loc[m, ["order_id", "customer_state", "seller_states", "order_approved_at",
                     "order_estimated_delivery_date"]].copy()
    out["days_since_approval"] = ((D - out["order_approved_at"]).dt.total_seconds() / 86400).round(1)
    return out.sort_values("days_since_approval", ascending=False)
