"""운영 모니터링: 모델을 배포한 뒤 '언제 믿으면 안 되는가'를 알려 주는 지표.

1) 피처 분포 변화 (PSI, Population Stability Index): 최근 1주 vs 직전 4주
     PSI < 0.10 안정 / 0.10~0.25 주의 / > 0.25 경보 (업계 관행 기준)
2) 예측 수준 추적: 주별 예상 지연 건수(확률 합) vs 확정된 실제 지연 건수
     라벨은 2~4주 뒤 확정되므로, 확정된 주문만으로 '예측/실제 비율'을 계산한다
3) 점수 분포 변화: 이번 주 위험 점수 분포 vs 직전 4주
"""
import numpy as np
import pandas as pd

PSI_WARN, PSI_ALERT = 0.10, 0.25


def psi(expected, actual, bins=10):
    """수치형은 기준 구간의 분위수로, 범주형은 범주별 비율로 계산. 결측은 별도 범주."""
    e = pd.Series(expected)
    a = pd.Series(actual)
    if pd.api.types.is_numeric_dtype(e) and e.nunique() > bins:
        edges = np.unique(np.nanquantile(e, np.linspace(0, 1, bins + 1)))
        edges[0], edges[-1] = -np.inf, np.inf
        e_b = pd.cut(e, edges).astype(str)
        a_b = pd.cut(a, edges).astype(str)
    else:
        e_b, a_b = e.astype(str), a.astype(str)
    cats = sorted(set(e_b) | set(a_b))
    ep = e_b.value_counts(normalize=True).reindex(cats, fill_value=0).values + 1e-4
    ap = a_b.value_counts(normalize=True).reindex(cats, fill_value=0).values + 1e-4
    return float(np.sum((ap - ep) * np.log(ap / ep)))


def feature_drift(X: pd.DataFrame, time: pd.Series, week_start, ref_weeks=4, top=10):
    week_start = pd.Timestamp(week_start)
    cur = (time >= week_start) & (time < week_start + pd.Timedelta(7, unit="D"))
    ref = (time >= week_start - pd.Timedelta(ref_weeks, unit="W")) & (time < week_start)
    rows = [{"feature": c, "psi": psi(X.loc[ref, c], X.loc[cur, c])} for c in X.columns]
    out = pd.DataFrame(rows).sort_values("psi", ascending=False)
    out["status"] = np.select([out["psi"] > PSI_ALERT, out["psi"] > PSI_WARN], ["경보", "주의"], "안정")
    return out.head(top)


def prediction_level_tracking(df, scores: pd.Series, decision_col, as_of):
    """as_of 시점에 라벨이 확정된 예측들만으로 주별 '예측 합 / 실제 합' (1에서 멀수록 재보정 필요)."""
    as_of = pd.Timestamp(as_of)
    d = df.loc[scores.index]
    settled = d["order_estimated_delivery_date"] < as_of.normalize()
    wk = d[decision_col].dt.to_period("W").dt.start_time
    t = pd.DataFrame({"week": wk, "pred": scores, "actual": d["is_late"], "settled": settled})
    g = t.groupby("week").agg(orders=("pred", "size"), settled_share=("settled", "mean"),
                              expected_late=("pred", "sum"))
    s = t[t["settled"]].groupby("week").agg(settled_expected=("pred", "sum"), settled_actual=("actual", "sum"))
    g = g.join(s)
    g["ratio_pred_to_actual"] = g["settled_expected"] / g["settled_actual"].replace(0, np.nan)
    return g
