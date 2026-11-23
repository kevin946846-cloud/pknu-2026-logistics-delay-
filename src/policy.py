"""사전 대응 방안 효과 시뮬레이션 (3월 주간 재학습 예측 기준).

모든 정책은 '매주 그 주 주문 중 위험 점수 상위 K%'를 대상으로 한다.
배송 자체는 조치와 무관하게 실제와 같다고 가정한다 (보수적 가정: 독촉·우선 배송으로 실제 배송이
빨라지는 효과는 데이터로 추정할 수 없으므로 0으로 둔다).
"""
import numpy as np
import pandas as pd


def flag_top_k(pred: pd.DataFrame, score_col: str, k_rate: float) -> np.ndarray:
    flags = np.zeros(len(pred), dtype=bool)
    for _, idx in pred.groupby("week").indices.items():
        k = int(round(len(idx) * k_rate))
        if k:
            flags[idx[np.argsort(-pred[score_col].values[idx])[:k]]] = True
    return flags


def capture_curve(pred, score_cols, k_rates):
    y = pred["is_late"].values
    rows = []
    for col in score_cols:
        for k in k_rates:
            f = flag_top_k(pred, col, k)
            rows.append({"score": col, "k_rate": k, "flagged": int(f.sum()),
                         "late_caught": int(y[f].sum()), "precision": y[f].mean() if f.any() else np.nan,
                         "recall": y[f].sum() / y.sum()})
    return pd.DataFrame(rows)


def eta_revision_sim(pred, orders, score_col, k_rate, extra_days, decision_col):
    """정책: 고위험 주문에 '판단 시점에' 수정 예정일(기존 + extra_days)을 미리 안내.

    효과 지표
      * 약속 위반 감소: 수정 예정일 기준으로도 늦은 주문 수 (고객 입장의 '약속 어김')
      * 사전 안내 받은 지연 고객 비율 / 평균 안내 시점 (예정일 며칠 전에 알렸는가)
      * 비용: 실제로는 정시였는데 늦게 안내받은 고객 수 (불필요한 안내)
    """
    f = flag_top_k(pred, score_col, k_rate)
    o = orders.loc[pred.index]
    y = pred["is_late"].values.astype(bool)
    delivered = o["order_delivered_customer_date"].dt.normalize()
    est = o["order_estimated_delivery_date"]
    revised = est + pd.to_timedelta(np.where(f, extra_days, 0), unit="D")
    late_after = (delivered > revised).values
    lead = (est - o[decision_col].dt.normalize()).dt.days.values
    return {
        "score": score_col, "k_rate": k_rate, "extra_days": extra_days,
        "flagged": int(f.sum()),
        "late_before": int(y.sum()),
        "late_after": int(late_after.sum()),
        "broken_promise_reduction": 1 - late_after.sum() / y.sum(),
        "late_notified_in_advance": int((f & y).sum()),
        "late_notified_share": (f & y).sum() / y.sum(),
        "median_notice_days_before_eta": float(np.median(lead[f & y])) if (f & y).any() else np.nan,
        "unnecessary_notices": int((f & ~y).sum()),
        "promise_kept_per_100_notices": 100 * (y.sum() - late_after.sum()) / max(1, f.sum()),
    }


def net_benefit(curve: pd.DataFrame, benefit_per_catch: float, cost_per_check: float):
    """점검 1건 비용 대비 지연 1건 사전 포착 편익. 비율만 의미가 있으므로 cost=1 기준 상대값."""
    c = curve.copy()
    c["net"] = benefit_per_catch * c["late_caught"] - cost_per_check * c["flagged"]
    return c
