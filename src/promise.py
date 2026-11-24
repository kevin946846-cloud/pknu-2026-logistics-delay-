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


# ---------------------------------------------------------------------------
# 운영용 약속일 엔진
# ---------------------------------------------------------------------------
class PromiseEngine:
    """구매 시점에 고객에게 안내할 배송 예정일을 산정한다.

        eng = PromiseEngine().fit(orders, as_of="2018-03-12")   # 학습 + ACI 상태 보정
        out = eng.promise(orders, eng.orders_purchased_on(orders))  # 그날 주문의 약속일
        eng.save("models/promise.joblib")

    * 분위 수준 q = 1 − α 는 ACI 로 목표 정시율(config.PROMISE_TARGET_ON_TIME)에 맞춰 자동 조정된다.
      fit 시점까지 '이미 확정된' 약속 결과만으로 α 를 데운다 (미래 정보 미사용).
    * cost_ratio 를 주면 ACI 대신 비용 기반 고정 분위 q = c_late / (c_late + c_long) 를 쓴다 (Salari et al. 2022).
    """

    def __init__(self, target_on_time=None, gamma=None, cost_ratio=None):
        self.target = target_on_time or config.PROMISE_TARGET_ON_TIME
        self.gamma = gamma or config.PROMISE_ACI_GAMMA
        self.cost_ratio = cost_ratio  # c_late / c_long
        self.alpha_ = 1 - self.target
        self.as_of = None

    # -------------------------------------------------------------- 학습
    def _features(self, df):
        from .features import build_features, feature_lists
        X = build_features(df, "A", realtime=False)
        n, c = feature_lists("A", realtime=False, drop=("orders_prev_7d", "orders_prev_7d_to_customer_state"))
        cols = [f for f in n + c if f not in config.PROMISE_EXCLUDED_FEATURES]
        return X[cols]

    def fit(self, orders, as_of):
        from .pipeline import mask_future, prepare_orders
        self.as_of = pd.Timestamp(as_of)
        df = prepare_orders(mask_future(orders, self.as_of))
        X = self._features(df)
        self.model_ = purchase_time_model(df, X, self.as_of)
        self.sigma_ = self.model_.params["aft_loss_distribution_scale"]
        self._warm_start_aci(df, X)
        return self

    def _warm_start_aci(self, df, X):
        """과거 주문에 같은 규칙을 적용해, as_of 이전에 확정된 결과만으로 α 를 갱신."""
        start = self.as_of - pd.Timedelta(days=config.PROMISE_ACI_LOOKBACK_DAYS)
        hist = df[(df[PURCHASE] >= start) & (df[PURCHASE] < self.as_of.normalize())]
        if not len(hist):
            return
        mu = pd.Series(self.model_.predict_mu(X.loc[hist.index]), index=hist.index)
        _, _, log = aci_promises(hist, mu, self.sigma_, self.target, self.gamma, q_bounds=config.PROMISE_Q_BOUNDS)
        # aci_promises 는 마지막 구매일까지만 갱신 → 그 이후 as_of 전날까지 확정된 결과도 반영
        self.alpha_ = float(log["alpha"].iloc[-1])
        self._replay_tail(hist, mu)

    def _replay_tail(self, hist, mu):
        last = hist[PURCHASE].max().normalize()
        q0 = self.quantile
        pr = promise_dates(hist[PURCHASE], mu, self.sigma_, q0)
        delivered = hist["order_delivered_customer_date"].dt.normalize()
        late = (delivered > pr).astype(int)
        reveal = delivered.where(late == 0, pr + pd.Timedelta(days=1))
        for day in pd.date_range(last + pd.Timedelta(days=1), self.as_of.normalize() - pd.Timedelta(days=1)):
            r = late[reveal == day]
            if len(r):
                self.alpha_ += self.gamma * ((1 - self.target) - float(r.mean()))

    @property
    def quantile(self):
        if self.cost_ratio is not None:
            return self.cost_ratio / (1 + self.cost_ratio)
        return float(np.clip(1 - self.alpha_, *config.PROMISE_Q_BOUNDS))

    # -------------------------------------------------------------- 산정
    def orders_purchased_on(self, orders, day=None):
        day = pd.Timestamp(day or self.as_of).normalize()
        t = pd.to_datetime(orders[PURCHASE])
        return orders.loc[(t >= day) & (t < day + pd.Timedelta(days=1)), "order_id"]

    def promise(self, orders, order_ids):
        from .pipeline import mask_future, prepare_orders
        ids = set(order_ids)
        cutoff = pd.to_datetime(orders.loc[orders["order_id"].isin(ids), PURCHASE]).min()
        df = prepare_orders(mask_future(orders, cutoff))
        q_idx = df.index[df["order_id"].isin(ids)]
        X = self._features(df).loc[q_idx]
        mu = self.model_.predict_mu(X)
        q = self.quantile
        p = df.loc[q_idx, PURCHASE]
        pr = promise_dates(p, pd.Series(mu, index=q_idx), self.sigma_, q)
        med = (p + pd.to_timedelta(np.exp(mu), unit="D")).dt.normalize()
        out = pd.DataFrame({
            "order_id": df.loc[q_idx, "order_id"].values,
            "customer_state": df.loc[q_idx, "customer_state"].values,
            "purchase_date": p.dt.date.values,
            "promise_date": pr.dt.date.values,
            "promise_days": (pr - p.dt.normalize()).dt.days.values,
            "expected_delivery_median": med.dt.date.values,
            "quantile_used": round(q, 4),
            "olist_estimate": df.loc[q_idx, "order_estimated_delivery_date"].dt.date.values,
        })
        out["vs_olist_days"] = (pd.to_datetime(out["promise_date"]) - pd.to_datetime(out["olist_estimate"])).dt.days
        return out

    def update(self, revealed_late):
        """운영 중 매일 호출: 그날 확정된 약속 결과(1=지연, 0=정시)로 α 갱신 (Gibbs & Candès 2021)."""
        r = np.asarray(revealed_late, dtype=float)
        if len(r):
            self.alpha_ += self.gamma * ((1 - self.target) - r.mean())
        return self.quantile

    def save(self, path):
        import joblib
        from pathlib import Path
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"kind": "PromiseEngine", "engine": self}, path)
        return path

    @staticmethod
    def load(path):
        import joblib
        obj = joblib.load(path)
        if obj.get("kind") != "PromiseEngine":
            raise ValueError("약속일 엔진 파일이 아닙니다")
        return obj["engine"]
