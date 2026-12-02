"""판단 시점에 '이미 결과가 확정된' 다른 주문만으로 만드는 실시간 경로 상태 피처.

아이디어
--------
지연율 상승의 주된 원인은 운송 구간의 일시적 정체(1월 7.5일 → 2월 말 12일)였다.
이런 정체는 주문 자체의 속성으로는 보이지 않지만, 판단 시점 직전에 수령이 끝난
같은 경로 주문들의 결과에는 이미 드러나 있다. 운영 담당자가 실제로 볼 수 있는
'최근 배송 실적 게시판'을 피처로 옮긴 것이다.

누수 방지 규칙
--------------
주문 i 의 판단 시점을 t_i 라고 할 때, 다른 주문 j 의 정보는 다음 경우에만 사용한다.
  * 수령 완료 결과:  delivered_j < t_i
  * 진행 중 지연 확정: purchase_j < t_i  이고  date(t_i) > estimated_j  이고  delivered_j >= t_i
    (예정일이 이미 지났는데 아직 수령되지 않았으므로 지연이 확정된 상태)
주문 i 자신은 delivered_i > t_i 이므로 자동으로 제외된다.
"""
import numpy as np
import pandas as pd

DAY = np.timedelta64(1, "D")


def _to_ns(s: pd.Series) -> np.ndarray:
    return s.values.astype("datetime64[ns]")


def _window_stats(ev_time, ev_vals: dict, q_time, window_days):
    """정렬된 이벤트 시각 ev_time 에 대해 [q - window, q) 구간 합계와 개수."""
    order = np.argsort(ev_time)
    ev_time = ev_time[order]
    lo = np.searchsorted(ev_time, q_time - window_days * DAY, side="left")
    hi = np.searchsorted(ev_time, q_time, side="left")  # 엄격히 t 이전
    out = {"n": (hi - lo).astype(float)}
    for name, v in ev_vals.items():
        cs = np.concatenate([[0.0], np.cumsum(v[order])])
        out[name] = cs[hi] - cs[lo]
    return out


def _open_overdue(purchase, est_date, delivered, q_time, chunk=1500):
    """판단 시점 기준 진행 중 주문 수와, 그중 예정일이 이미 지난 주문 수."""
    q_day = q_time.astype("datetime64[D]").astype("datetime64[ns]")
    inflight = np.zeros(len(q_time))
    overdue = np.zeros(len(q_time))
    for s in range(0, len(q_time), chunk):
        q = q_time[s:s + chunk, None]
        qd = q_day[s:s + chunk, None]
        open_ = (purchase[None, :] < q) & (delivered[None, :] >= q)
        inflight[s:s + chunk] = open_.sum(1)
        overdue[s:s + chunk] = (open_ & (qd > est_date[None, :])).sum(1)
    return inflight, overdue


def known_outcome_features(df: pd.DataFrame, decision_col: str, prefix: str,
                           window_days: int = 14, prior_strength: float = 15.0) -> pd.DataFrame:
    """customer_state 단위, 판매자→고객 권역 경로 단위, 전체 단위의 최근 실적 피처."""
    from . import config

    t = _to_ns(df[decision_col])
    purchase = _to_ns(df["order_purchase_timestamp"])
    carrier = _to_ns(df["order_delivered_carrier_date"])
    delivered = _to_ns(df["order_delivered_customer_date"])
    est = _to_ns(df["order_estimated_delivery_date"])
    late = df["is_late"].values.astype(float)
    transit = (delivered - carrier) / DAY
    total = (delivered - purchase) / DAY

    seller_region = df["seller_states"].str.split("|").str[0].map(config.REGION).fillna("?")
    keys = {
        "all": pd.Series("all", index=df.index),
        "cs": df["customer_state"],
        "lane": seller_region + "->" + df["customer_state"].map(config.REGION).fillna("?"),
    }

    out = pd.DataFrame(index=df.index)
    glob = None
    for kname, key in keys.items():
        res = {c: np.full(len(df), np.nan) for c in ["n", "late", "transit", "total", "inflight", "overdue"]}
        for g, idx in key.groupby(key).groups.items():
            pos = df.index.get_indexer(idx)
            st = _window_stats(delivered[pos], {"late": late[pos], "transit": transit[pos], "total": total[pos]},
                               t[pos], window_days)
            for c in ["n", "late", "transit", "total"]:
                res[c][pos] = st[c]
            if kname != "lane":
                inf, ovd = _open_overdue(purchase[pos], est[pos], delivered[pos], t[pos])
                res["inflight"][pos], res["overdue"][pos] = inf, ovd

        n = res["n"]
        raw_rate = np.where(n > 0, res["late"] / np.maximum(n, 1), np.nan)
        if kname == "all":
            glob = raw_rate
            rate = raw_rate
        else:  # 표본이 적은 경로는 전체 최근 지연율 쪽으로 수축
            # glob 이 결측인 경우는 데이터 시작 직후(1월 초, 최근 14일 안에 수령 완료 주문이 하나도 없을 때)뿐이다.
            # 이 구간은 학습에서 빠지는 워밍업(~1/7)이라 학습·평가 행에는 이 대체값이 쓰이지 않는다.
            # 운영(DelayRiskModel)에서는 mask_future() 로 미래 결과를 지운 뒤 호출하므로 평균에 미래 정보가 섞이지 않는다.
            prior = np.nan_to_num(glob, nan=np.nanmean(glob))
            rate = (res["late"] + prior_strength * prior) / (n + prior_strength)
        p = f"{prefix}_{kname}"
        out[f"{p}_late_rate"] = rate
        out[f"{p}_transit_mean"] = np.where(n > 0, res["transit"] / np.maximum(n, 1), np.nan)
        out[f"{p}_total_mean"] = np.where(n > 0, res["total"] / np.maximum(n, 1), np.nan)
        out[f"{p}_n"] = n
        if kname != "lane":
            out[f"{p}_open_overdue"] = res["overdue"]
            out[f"{p}_open_overdue_share"] = res["overdue"] / np.maximum(res["inflight"], 1)
    return out


def label_known_mask(df: pd.DataFrame, T) -> pd.Series:
    """시각 T 에 라벨이 '편향 없이' 확정된 주문 = T 이전 구매 & 배송 예정일이 T 의 날짜보다 이전.

    단순히 'T 이전에 수령 완료된 주문'을 쓰면 빨리 도착한 주문만 모이므로 지연율이 크게 과소추정된다
    (3/1 기준 실제 9.8% vs 수령 완료분 3.8%). 예정일이 지난 주문은 정시·지연 여부가 모두 확정되어
    있고, 선택 기준(예정일)이 판단 시점에 알 수 있는 값이므로 결과에 따른 선택 편향이 없다.
    """
    T = pd.Timestamp(T)
    return (df["order_purchase_timestamp"] < T) & (df["order_estimated_delivery_date"] < T.normalize())


def recent_matured_late_rate(df: pd.DataFrame, T, days: int = 7) -> float:
    """T 직전 days 일 동안 예정일이 도래한(=라벨 확정된) 주문의 지연율 — 현재 지연 수준의 최신 추정치."""
    T = pd.Timestamp(T).normalize()
    est = df["order_estimated_delivery_date"]
    m = (est < T) & (est >= T - pd.Timedelta(days, unit="D"))
    return float(df.loc[m, "is_late"].mean())
