"""배송 예정일(약속일) 산정 정책.

[1] Salari, Liu & Shen (2022), "Real-Time Delivery Time Forecasting and Promising in Online Retailing:
    When Will Your Package Arrive?", Manufacturing & Service Operations Management 24(3):1421-1436.
    → 배송 소요시간 '분포'를 예측하고, 비용을 고려한 분위수로 약속일을 정한다.
      늦은 배송 1일의 비용 c_late, 약속 1일 연장의 비용 c_long 이면 최적 분위 = c_late / (c_late + c_long)
      (뉴스벤더 임계 분위와 같은 구조).
[2] Gibbs & Candès (2021), "Adaptive Conformal Inference Under Distribution Shift", NeurIPS 34.
    → 분포가 바뀌어도 장기 적중률(여기서는 정시율)을 목표에 맞추도록 분위 수준 α_t 를 온라인으로 조정:
         α_{t+1} = α_t + γ (α* − err_t)
      배송 결과는 늦게 확정되므로(지연 피드백), err_t 는 '그날 결과가 확정된 약속들'의 지연 비율로 둔다.
      결과 확정 시점 = 약속일 이전에 수령되면 수령일(정시), 아니면 약속일 다음날(지연).
"""
import numpy as np
import pandas as pd
from scipy.stats import norm

from . import config
from .survival import SurvivalDelayModel

PURCHASE = "order_purchase_timestamp"


def purchase_time_model(df, X, T, **kw):
    """구매 시점에 소요시간 분포를 예측하는 생존 모델 (승인 소요 등 구매 이후 정보 제외)."""
    st = {**config.SURVIVAL_SETTINGS["A"], **kw}
    return SurvivalDelayModel(PURCHASE, **st).fit(df, X, T)


def weekly_duration_params(df, X, week_starts, end):
    """주마다 재학습한 모델로 각 주문의 로그 소요시간 분포 (μ, σ) — 구매 시각 기준 일 단위."""
    starts = list(week_starts) + [end]
    mu = pd.Series(np.nan, index=df.index)
    sigma = np.nan
    for s, e in zip(starts[:-1], starts[1:]):
        wk = (df[PURCHASE] >= s) & (df[PURCHASE] < e)
        if wk.sum():
            m = purchase_time_model(df, X, s)
            mu[wk] = m.predict_mu(X[wk])
            sigma = m.params["aft_loss_distribution_scale"]
    return mu, sigma


def promise_dates(purchase, mu, sigma, q):
    """분위 q 의 소요시간으로 약속일 산정 (q 는 스칼라 또는 주문별 배열)."""
    days = np.exp(mu + norm.ppf(np.clip(q, 1e-4, 1 - 1e-4)) * sigma)
    return (purchase + pd.to_timedelta(days, unit="D")).dt.normalize()


def evaluate_promises(df, promise):
    delivered = df["order_delivered_customer_date"].dt.normalize()
    late = (delivered > promise).astype(int)
    days = (promise - df[PURCHASE].dt.normalize()).dt.days
    return late, days


def aci_promises(df, mu, sigma, target_on_time=0.90, gamma=0.01, start=None, end=None, q_bounds=(0.5, 0.995),
                 groups=None):
    """적응형 컨포멀 추론(ACI)으로 일별 분위를 조정하며 약속일 산정. 결과 확정 지연을 반영.

    groups: 주문별 그룹(예: 고객 권역)을 주면 그룹마다 α 를 따로 조정 → 모든 그룹이 같은 목표 정시율로 수렴
    반환: 주문별 약속일, 사용 분위, 일별 분위 기록
    """
    if groups is not None:
        parts = [aci_promises(df.loc[idx], mu.loc[idx], sigma, target_on_time, gamma, start, end, q_bounds)
                 for _, idx in pd.Series(groups).loc[mu.dropna().index].groupby(groups).groups.items()]
        logs = []
        for (g, _), part in zip(pd.Series(groups).loc[mu.dropna().index].groupby(groups), parts):
            logs.append(part[2].assign(group=g))
        return (pd.concat([p[0] for p in parts]).sort_index(), pd.concat([p[1] for p in parts]).sort_index(),
                pd.concat(logs))
    alpha_star = 1 - target_on_time
    d = df.loc[mu.dropna().index]
    if start is not None:
        d = d[d[PURCHASE] >= start]
    if end is not None:
        d = d[d[PURCHASE] < end]
    days = pd.date_range(d[PURCHASE].min().normalize(), d[PURCHASE].max().normalize(), freq="D")
    alpha = alpha_star
    promise = pd.Series(pd.NaT, index=d.index, dtype="datetime64[ns]")
    q_used = pd.Series(np.nan, index=d.index)
    pending = []  # (확정일, 지연 여부)
    log = []
    delivered = d["order_delivered_customer_date"].dt.normalize()
    for day in days:
        # 1) 오늘까지 확정된 결과로 α 갱신 (오늘 확정분)
        revealed = [late for (r, late) in pending if r == day]
        if revealed:
            err = float(np.mean(revealed))
            alpha = alpha + gamma * (alpha_star - err)
        q = float(np.clip(1 - alpha, *q_bounds))
        # 2) 오늘 구매 주문에 약속일 부여
        today = d.index[d[PURCHASE].dt.normalize() == day]
        if len(today):
            pr = promise_dates(d.loc[today, PURCHASE], mu[today], sigma, q)
            promise[today] = pr
            q_used[today] = q
            for i in today:
                late = int(delivered[i] > pr[i])
                reveal_day = delivered[i] if not late else pr[i] + pd.Timedelta(days=1)
                pending.append((reveal_day, late))
        log.append({"day": day, "q": q, "alpha": alpha, "revealed": len(revealed)})
    return promise, q_used, pd.DataFrame(log)
