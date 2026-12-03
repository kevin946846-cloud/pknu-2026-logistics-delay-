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
            # anti-windup: 분위가 경계에 닿으면 α 도 그 범위에서 멈춘다 (경계에서 누적된 오차가 회복을 늦추지 않게)
            alpha = float(np.clip(alpha + gamma * (alpha_star - err), 1 - q_bounds[1], 1 - q_bounds[0]))
        q = float(np.clip(1 - alpha, *q_bounds))
        # 2) 오늘 구매 주문에 약속일 부여
        today = d.index[d[PURCHASE].dt.normalize() == day]
        if len(today):
            sig = sigma.loc[today].values if isinstance(sigma, pd.Series) else sigma
            pr = promise_dates(d.loc[today, PURCHASE], mu[today], sig, q)
            promise[today] = pr
            q_used[today] = q
            for i in today:
                late = int(delivered[i] > pr[i])
                reveal_day = delivered[i] if not late else pr[i] + pd.Timedelta(1, unit="D")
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

    def __init__(self, target_on_time=None, gamma=None, cost_ratio=None, group_calibration=None, group_scale=None):
        self.target = target_on_time or config.PROMISE_TARGET_ON_TIME
        self.gamma = gamma or config.PROMISE_ACI_GAMMA
        self.cost_ratio = cost_ratio  # c_late / c_long
        self.group_calibration = (config.PROMISE_GROUP_CALIBRATION if group_calibration is None
                                  else group_calibration)
        self.group_scale = config.PROMISE_GROUP_SCALE if group_scale is None else group_scale
        self.alpha_ = 1 - self.target
        self.offsets_ = {}
        self.scale_ratio_ = {}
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
        if self.group_calibration:
            self._calibrate_groups(df, X)
        if self.group_scale:
            self._estimate_group_scales(df, X)
        self._warm_start_aci(df, X)
        return self

    # -------------------------------------------------------------- 권역별 scale (σ_g)
    def _sigma(self, df, idx):
        """주문별 σ = 전체 σ × 권역 비율 (group_scale 미사용 시 전체 σ)."""
        s = pd.Series(self.sigma_, index=idx, dtype=float)
        if self.scale_ratio_:
            s = s * self._group(df.loc[idx]).map(self.scale_ratio_).fillna(1.0).values
        return s

    def _estimate_group_scales(self, df, X):
        """권역별 σ 를 중도절단 최대우도로 추정 — 배송 중 주문까지 포함해 최신 정보를 쓴다.

        log L_g(σ) = Σ_완료 [log φ(z) − log σ] + Σ_진행중 log(1 − Φ(z)),  z = (log d − μ)/σ
        μ 는 학습한 모델의 예측(표본 내)이라 σ 절대값은 작게 나오므로 '전체 대비 비율'만 쓰고,
        전체 수준은 ACI 가 맡는다. 주문 수가 적은 권역은 비율 1 쪽으로 축소.
        """
        from scipy.optimize import minimize_scalar
        from .survival import survival_targets
        use, lo, hi, done = survival_targets(df, PURCHASE, self.as_of)
        idx = df.index[use]
        mu = self.model_.predict_mu(X.loc[idx])
        lo_, done_ = np.log(lo[use]), done[use]
        g = self._group(df.loc[idx]).values

        def mle(mask):
            def nll(sig):
                z = (lo_[mask] - mu[mask]) / sig
                d = done_[mask]
                return -(np.sum(norm.logpdf(z[d]) - np.log(sig)) + np.sum(norm.logsf(z[~d])))
            return minimize_scalar(nll, bounds=(0.05, 3.0), method="bounded").x

        s_all = mle(np.ones(len(idx), dtype=bool))
        for grp in np.unique(g):
            m = g == grp
            n_events = int(done_[m].sum())
            if n_events < 20:
                continue
            w = n_events / (n_events + config.PROMISE_GROUP_SCALE_SHRINK)
            self.scale_ratio_[grp] = float(w * mle(m) / s_all + (1 - w) * 1.0)

    # -------------------------------------------------------------- 권역별 컨포멀 보정
    def _group(self, df):
        return df["customer_state"].map(config.REGION).fillna("?")

    def _mu(self, df, X):
        """권역 보정을 반영한 위치 모수: μ' = μ + σ·(z_g − z_전체). 권역 간 상대 차이만 반영."""
        mu = pd.Series(self.model_.predict_mu(X), index=X.index)
        if self.offsets_:
            mu = mu + self._group(df.loc[X.index]).map(self.offsets_).fillna(0.0) * self.sigma_
        return mu

    def _calibrate_groups(self, df, X):
        """그룹별(Mondrian) 컨포멀 보정 — 결과가 충분히 확정된 과거 코호트의 표준화 잔차 분위.

        코호트: 구매일이 as_of − 75일 ~ as_of − 30일 (대부분 수령 완료). 아직 미수령이면 '미적중'으로 보수 처리.
        주문이 적은 권역은 전체 분위 쪽으로 수축: w = n / (n + PROMISE_GROUP_SHRINK).
        """
        lo = self.as_of - pd.Timedelta(config.PROMISE_GROUP_COHORT_DAYS[1], unit="D")
        hi = self.as_of - pd.Timedelta(config.PROMISE_GROUP_COHORT_DAYS[0], unit="D")
        coh = df.index[(df[PURCHASE] >= lo) & (df[PURCHASE] < hi)]
        if len(coh) < 200:
            return
        mu = pd.Series(self.model_.predict_mu(X.loc[coh]), index=coh)
        dur = (df.loc[coh, "order_delivered_customer_date"] - df.loc[coh, PURCHASE]).dt.total_seconds() / 86400
        done = df.loc[coh, "order_delivered_customer_date"] < self.as_of
        r = ((np.log(dur.clip(lower=0.05)) - mu) / self.sigma_).where(done, np.inf)
        # 권역 간 '상대적' 차이만 담는다 (z_g − z_전체). 전체 수준은 ACI 가 맡는다 —
        # 보정 코호트가 과거(30~75일 전)라 수준까지 옮기면 국면 변화 때 어긋나기 때문.
        z_all = float(np.quantile(r, self.target))
        g = self._group(df.loc[coh])
        for grp, rr in r.groupby(g):
            w = len(rr) / (len(rr) + config.PROMISE_GROUP_SHRINK)
            z_g = w * float(np.quantile(rr, self.target)) + (1 - w) * z_all
            self.offsets_[grp] = z_g - z_all
        self.offsets_["?"] = 0.0

    def _warm_start_aci(self, df, X):
        """과거 주문에 같은 규칙을 적용해, as_of 이전에 확정된 결과만으로 α 를 갱신."""
        start = self.as_of - pd.Timedelta(config.PROMISE_ACI_LOOKBACK_DAYS, unit="D")
        hist = df[(df[PURCHASE] >= start) & (df[PURCHASE] < self.as_of.normalize())]
        if not len(hist):
            return
        mu = self._mu(df, X.loc[hist.index])
        sig = self._sigma(df, hist.index)
        _, _, log = aci_promises(hist, mu, sig if self.scale_ratio_ else self.sigma_, self.target, self.gamma,
                                 q_bounds=config.PROMISE_Q_BOUNDS)
        # aci_promises 는 마지막 구매일까지만 갱신 → 그 이후 as_of 전날까지 확정된 결과도 반영
        self.alpha_ = float(log["alpha"].iloc[-1])
        self._replay_tail(hist, mu, sig.values)

    def _replay_tail(self, hist, mu, sig=None):
        last = hist[PURCHASE].max().normalize()
        q0 = self.quantile
        pr = promise_dates(hist[PURCHASE], mu, self.sigma_ if sig is None else sig, q0)
        delivered = hist["order_delivered_customer_date"].dt.normalize()
        late = (delivered > pr).astype(int)
        reveal = delivered.where(late == 0, pr + pd.Timedelta(1, unit="D"))
        for day in pd.date_range(last + pd.Timedelta(1, unit="D"), self.as_of.normalize() - pd.Timedelta(1, unit="D")):
            r = late[reveal == day]
            if len(r):
                self.update(r.values)

    @property
    def quantile(self):
        if self.cost_ratio is not None:
            return self.cost_ratio / (1 + self.cost_ratio)
        return float(np.clip(1 - self.alpha_, *config.PROMISE_Q_BOUNDS))

    # -------------------------------------------------------------- 산정
    def orders_purchased_on(self, orders, day=None):
        day = pd.Timestamp(day or self.as_of).normalize()
        t = pd.to_datetime(orders[PURCHASE])
        return orders.loc[(t >= day) & (t < day + pd.Timedelta(1, unit="D")), "order_id"]

    def promise(self, orders, order_ids):
        from .pipeline import mask_future, prepare_orders
        ids = set(order_ids)
        cutoff = pd.to_datetime(orders.loc[orders["order_id"].isin(ids), PURCHASE]).min()
        df = prepare_orders(mask_future(orders, cutoff))
        q_idx = df.index[df["order_id"].isin(ids)]
        X = self._features(df).loc[q_idx]
        mu_raw = self.model_.predict_mu(X)
        mu = self._mu(df, X)
        q = self.quantile
        p = df.loc[q_idx, PURCHASE]
        sig = self._sigma(df, q_idx)
        pr = promise_dates(p, mu, sig.values, q)
        med = (p + pd.to_timedelta(np.exp(mu_raw), unit="D")).dt.normalize()
        out = pd.DataFrame({
            "order_id": df.loc[q_idx, "order_id"].values,
            "customer_state": df.loc[q_idx, "customer_state"].values,
            "purchase_date": p.dt.date.values,
            "promise_date": pr.dt.date.values,
            "promise_days": (pr - p.dt.normalize()).dt.days.values,
            "expected_delivery_median": med.dt.date.values,
            "quantile_used": round(q, 4),
            "sigma_used": sig.values,
            "olist_estimate": df.loc[q_idx, "order_estimated_delivery_date"].dt.date.values,
        })
        out["vs_olist_days"] = (pd.to_datetime(out["promise_date"]) - pd.to_datetime(out["olist_estimate"])).dt.days
        return out

    def update(self, revealed_late):
        """운영 중 매일 호출: 그날 확정된 약속 결과(1=지연, 0=정시)로 α 갱신 (Gibbs & Candès 2021)."""
        r = np.asarray(revealed_late, dtype=float)
        if len(r):
            lo, hi = config.PROMISE_Q_BOUNDS
            self.alpha_ = float(np.clip(self.alpha_ + self.gamma * ((1 - self.target) - r.mean()), 1 - hi, 1 - lo))
        return self.quantile

    def update_soft(self, issued, deliveries, day):
        """빠른 피드백(채택): 최근 발행 약속들의 '현재 추정 지연 비율'로 α 갱신.

        issued: (order_id, promise_date, purchase_timestamp, mu_eff) 목록 — promise_record() 로 만든다
        deliveries: order_id → 수령일(미수령이면 NaT 또는 먼 미래)
        """
        deliv = pd.Series(deliveries).fillna(pd.Timestamp("2100-01-01"))
        est = soft_miss_estimate(issued, deliv, pd.Timestamp(day), self.sigma_, config.PROMISE_SOFT_WINDOW_DAYS)
        if est is not None:
            lo, hi = config.PROMISE_Q_BOUNDS
            self.alpha_ = float(np.clip(self.alpha_ + config.PROMISE_SOFT_GAMMA * ((1 - self.target) - est),
                                        1 - hi, 1 - lo))
        return self.quantile

    def promise_record(self, promised: pd.DataFrame, purchase_ts: pd.Series):
        """promise() 결과를 피드백용 기록으로: (order_id, 약속일, 구매 시각, 약속에 쓴 분포의 위치 모수)."""
        pdt = pd.to_datetime(promised["promise_date"])
        days = (pdt - pd.to_datetime(promised["purchase_date"])).dt.days.clip(lower=1).values
        sig = promised["sigma_used"].values if "sigma_used" in promised else np.full(len(promised), self.sigma_)
        mu_eff = np.log(days) - norm.ppf(promised["quantile_used"].values) * sig
        return list(zip(promised["order_id"], pdt, pd.to_datetime(purchase_ts.values), mu_eff, sig))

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


def soft_miss_estimate(issued, deliv, day, sigma, window_days=14):
    """최근 window 일 동안 발행한 약속들의 '현재 시점' 추정 지연 비율 (결과 확정을 기다리지 않는 피드백).

    확정된 약속은 실제 결과(0/1), 아직 배송 중인 약속은 생존 모델의 조건부 확률
    P(지연 | 지금까지 미수령) = S(τ)/S(e) 를 쓴다. τ=약속일 다음날까지, e=구매 후 경과일.
    """
    vals = []
    for rec in issued:
        o, p, purchase, mu = rec[:4]
        sig = rec[4] if len(rec) > 4 else sigma
        if purchase < day - pd.Timedelta(window_days, unit="D") or purchase >= day:
            continue
        d = deliv[o]
        if d < day:                       # 오늘 이전에 수령 → 결과 확정
            vals.append(float(d > p))
        elif p < day:                     # 약속일이 지났는데 미수령 → 지연 확정
            vals.append(1.0)
        else:                             # 아직 진행 중 → 조건부 지연 확률
            tau = (p + pd.Timedelta(1, unit="D") - purchase).total_seconds() / 86400
            e = max((day - purchase).total_seconds() / 86400, 0.05)
            s_tau = 1 - norm.cdf((np.log(tau) - mu) / sig)
            s_e = 1 - norm.cdf((np.log(e) - mu) / sig)
            vals.append(float(np.clip(s_tau / max(s_e, 1e-9), 0, 1)))
    return float(np.mean(vals)) if vals else None


def backtest_engine(orders, start, end, refit_weekday=0, soft_feedback_gamma="config", detail=False,
                    pid_kappa=0.0, gamma_experts=None, carry_alpha=False, **engine_kwargs):
    """운영 그대로의 백테스트: refit_weekday(월요일)마다 재학습, 그 외 날은 매일 갱신.
    soft_feedback_gamma=None 이면 그날 확정된 '발행 약속' 결과로 ACI 갱신(원형),
    값이 있으면 최근 약속들의 현재 추정 지연 비율(soft_miss_estimate)로 갱신. 기본은 config 설정.
    detail=True 이면 (요약 dict, 주문별 DataFrame[약속 일수·Olist 약속 일수·지연 여부·권역]) 을 돌려준다.
    확장 실험(scripts/20_promise_control.py, 기본값이면 기존과 같음):
      pid_kappa > 0 : 오차 변화량 항을 더한 PI 제어 (Angelopoulos 외 2023, Conformal PID 의 속도형)
                      α ← α + γ·e_t + κ·(e_t − e_{t−1}),  e_t = α* − 추정 지연 비율
      gamma_experts : 학습률 여러 개로 α 를 따로 갱신하고 평균 (AgACI/DtACI 의 단순형, Zaffran 외 2022)
      carry_alpha   : 월요일 재학습 때 α 를 과거 확정 결과로 다시 데우지 않고, 직전까지의 빠른 피드백 α 를 이어감"""
    if soft_feedback_gamma == "config":
        soft_feedback_gamma = config.PROMISE_SOFT_GAMMA if config.PROMISE_FEEDBACK == "soft" else None
    from .data import add_label
    df = add_label(orders.copy())
    deliv = df.set_index("order_id")["order_delivered_customer_date"].dt.normalize()
    issued, eng = [], None
    prev_err, experts = None, None
    for day in pd.date_range(start, pd.Timestamp(end) - pd.Timedelta(1, unit="D"), freq="D"):
        if eng is None or day.dayofweek == refit_weekday:
            prev_alpha = eng.alpha_ if (carry_alpha and eng is not None) else None
            eng = PromiseEngine(**engine_kwargs).fit(orders, day)
            if prev_alpha is not None:
                eng.alpha_ = prev_alpha
        elif soft_feedback_gamma is None:
            eng.update([int(deliv[r[0]] > r[1]) for r in issued
                        if (deliv[r[0]] if deliv[r[0]] <= r[1] else r[1] + pd.Timedelta(1, unit="D")) == day])
        if soft_feedback_gamma is not None:
            est = soft_miss_estimate(issued, deliv, day, eng.sigma_, config.PROMISE_SOFT_WINDOW_DAYS)
            if est is not None:
                lo, hi = config.PROMISE_Q_BOUNDS
                err = (1 - eng.target) - est
                if gamma_experts:
                    if experts is None:  # 재학습 뒤에도 전문가 상태는 이어간다
                        experts = [eng.alpha_] * len(gamma_experts)
                    experts = [float(np.clip(a + g * err, 1 - hi, 1 - lo)) for a, g in zip(experts, gamma_experts)]
                    eng.alpha_ = float(np.mean(experts))
                else:
                    step = soft_feedback_gamma * err + (pid_kappa * (err - prev_err) if prev_err is not None else 0.0)
                    eng.alpha_ = float(np.clip(eng.alpha_ + step, 1 - hi, 1 - lo))
                prev_err = err
        ids = eng.orders_purchased_on(orders, day)
        if len(ids):
            out = eng.promise(orders, ids)
            issued += eng.promise_record(out, df.set_index("order_id").loc[out["order_id"], PURCHASE])
    bt = pd.DataFrame([r[:2] for r in issued], columns=["order_id", "promise_date"]).set_index("order_id")
    meta = df.set_index("order_id").loc[bt.index]
    late = (deliv.loc[bt.index] > bt["promise_date"]).astype(int)
    days = (bt["promise_date"] - meta[PURCHASE].dt.normalize()).dt.days
    reg = meta["customer_state"].map(config.REGION)
    wk = meta[PURCHASE].dt.to_period("W").dt.start_time
    target = engine_kwargs.get("target_on_time") or config.PROMISE_TARGET_ON_TIME
    on_reg = (1 - late).groupby(reg).mean()
    summary = {"orders": len(bt), "on_time": 1 - late.mean(), "olist_on_time": 1 - meta["is_late"].mean(),
            "max_weekly_dev": (1 - late.groupby(wk).mean() - target).abs().max(),
            "mean_promise_days": days.mean(), "worst_region_on_time": on_reg.min(),
            "best_region_on_time": on_reg.max(), "region_gap": on_reg.max() - on_reg.min(),
            **{f"on_time_{k}": v for k, v in on_reg.items()},
            **{f"days_{k}": v for k, v in days.groupby(reg).mean().items()}}
    if detail:
        olist_days = (meta["order_estimated_delivery_date"].dt.normalize() - meta[PURCHASE].dt.normalize()).dt.days
        per = pd.DataFrame({"promise_days": days, "olist_days": olist_days, "late": late,
                            "olist_late": meta["is_late"].astype(int), "region": reg})
        return summary, per
    return summary
