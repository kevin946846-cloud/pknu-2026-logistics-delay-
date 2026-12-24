"""방법 후보 (c): 대리 피드백 지연 ACI — 지연 주문 놓침률(1 − 재현율) 목표 α 를 드리프트 하에서 지키는 경보 임계값.

설정: τ0 = 2018-02-15 에 AFT(중도절단 포함, 시작점 보정)를 한 번 학습하고, 이후 45일 동안 매일 들어오는 주문에 점수 p 를 매겨
      p ≥ θ_d 이면 '지연 위험' 경보. 드리프트는 τ0 부터 14일에 걸쳐 1 → δ 로 커짐(학습 후에 시작 → 모델은 모름).
목표: 실제 지연 주문 중 경보 못 받은 비율(놓침률) ≤ α = 0.2.
임계값 갱신(로짓 공간): logit θ_{d+1} = logit θ_d − γ (m̂_d − α)  (놓침률 추정이 α 보다 크면 θ 를 낮춤)
  m̂_d 는 최근 L 일 주문에 대한 놓침률 추정:
  - static         : 갱신 없음(τ0 직전 14일 확정 주문으로 정한 임계값)
  - aci_delayed    : 판단일 d 까지 라벨이 드러난 주문만 사용(예정일 경과 미도착 = 1, 예정일 전 도착 = 0)
  - aci_surrogate  : 드러난 주문은 참 라벨, 아직 안 드러난 주문은 생존모델 조건부 확률 S(e)/S(C_d)로 대체 (제안)
  - aci_oracle     : 참 라벨을 즉시 안다고 가정(상한)
평가: 테스트 기간 전체·후반 20일의 실제 놓침률, 경보 비율, 일별 놓침률이 α+0.1 을 넘은 날 수.
"""
from __future__ import annotations

import importlib.util
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.special import expit, logit
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("rq1", HERE / "30_rq1_semisynthetic.py")
rq1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rq1)

ALPHA, GAMMA, L_DAYS, H_DAYS = 0.2, 0.5, 14, 45


def fit_aft(Xtr, lo, hi, scale, seed):
    dtr = xgb.DMatrix(Xtr, enable_categorical=True)
    dtr.set_float_info("label_lower_bound", lo)
    dtr.set_float_info("label_upper_bound", hi)
    obs = np.isfinite(hi)
    params = dict(objective="survival:aft", aft_loss_distribution="normal", aft_loss_distribution_scale=scale,
                  tree_method="hist", learning_rate=0.05, max_depth=5, min_child_weight=10, subsample=0.8,
                  colsample_bytree=0.8, seed=seed, nthread=2, base_score=float(np.exp(np.median(np.log(lo[obs])))))
    return xgb.train(params, dtr, num_boost_round=300)


def run(X, t, mu, promised, delta, s, seed, aff=None):
    rng = np.random.default_rng(seed)
    t0 = (rq1.T0 - pd.Timestamp("2018-01-01")).days
    m_t = rq1.drift(t, t0, delta)
    if aff is not None:
        m_t = np.where(aff, m_t, 1.0)
    T = np.exp(mu + np.log(s) + np.log(m_t) + rq1.SIGMA * rng.standard_normal(len(t)))
    e = s * promised
    y = (T > e).astype(int)
    # 학습: τ0 직전 W 일
    win = (t >= t0 - rq1.W_DAYS) & (t < t0)
    C = t0 - t
    lo = np.where(T[win] <= C[win], T[win], C[win]).clip(min=0.01)
    hi = np.where(T[win] <= C[win], T[win], np.inf)
    bst = fit_aft(X[win], lo, hi, rq1.SIGMA, seed)
    # 보정 임계값: 학습 창에서 라벨이 확정된 주문(예정일 경과 or 도착) 전체로 놓침률 α 가 되게
    #  (12/24 첫 실행은 최근 14일만 써서 확정 지연 주문이 거의 없어 기본값 0.5로 떨어졌음)
    cal = win & ((T <= C) | (e <= C))
    stream = (t >= t0) & (t < t0 + H_DAYS)
    idx = np.where(cal | stream)[0]
    mu_hat = bst.predict(xgb.DMatrix(X.iloc[idx], enable_categorical=True), output_margin=True)
    sig = rq1.SIGMA
    p = 1 - norm.cdf((np.log(e[idx]) - mu_hat) / sig)
    pos = {k: i for i, k in enumerate(idx)}
    ci = np.array([pos[k] for k in np.where(cal)[0]])
    late_cal = p[ci][y[cal] == 1]
    theta0 = float(np.quantile(late_cal, ALPHA)) if len(late_cal) > 5 else 0.5
    si = np.array([pos[k] for k in np.where(stream)[0]])
    ts, Ts, es, ys, ps, mus = t[stream], T[stream], e[stream], y[stream], p[si], mu_hat[si]
    days = np.floor(ts - t0).astype(int)
    rows = []
    for method in ("static", "aci_delayed", "aci_surrogate", "aci_surrogate_bc", "aci_mix", "aci_oracle"):
        z = logit(np.clip(theta0, 1e-4, 1 - 1e-4))
        flag = np.zeros(len(ts), bool)
        daily = []
        b_trace = []
        for d in range(H_DAYS):
            today = days == d
            th = expit(z)
            flag[today] = ps[today] >= th
            # 하루 끝(판단 시각 t0 + d + 1)에서 최근 L 일 주문으로 놓침률 추정
            now = t0 + d + 1
            recent = (days <= d) & (days > d - L_DAYS)
            Cn = now - ts[recent]
            arrived = Ts[recent] <= Cn
            revealed = arrived | (es[recent] <= Cn)
            yr = ys[recent]
            if method == "aci_oracle":
                yhat, use = yr.astype(float), np.ones(recent.sum(), bool)
            elif method in ("aci_delayed", "aci_mix"):
                yhat, use = yr.astype(float), revealed
            else:  # surrogate: 미확정은 S(e)/S(C)
                b = 0.0
                if method == "aci_surrogate_bc":
                    # 편향 보정: 최근 7일 안에 예정일이 지난 주문(라벨 전부 확정, 선택 편향 없음)에서
                    # 평균 P(T>e | μ+b) 가 실제 지연률과 같아지는 위치 이동 b 를 찾음
                    mat = (ts + es <= now) & (ts + es > now - 7)
                    if mat.sum() >= 30:
                        tgt = ys[mat].mean()
                        f = lambda bb: (1 - norm.cdf((np.log(es[mat]) - mus[mat] - bb) / sig)).mean() - tgt
                        lo_b, hi_b = -3.0, 3.0
                        if f(lo_b) < 0 < f(hi_b):
                            for _ in range(40):
                                mid = (lo_b + hi_b) / 2
                                lo_b, hi_b = (mid, hi_b) if f(mid) < 0 else (lo_b, mid)
                            b = (lo_b + hi_b) / 2
                    b_trace.append(b)
                S_e = 1 - norm.cdf((np.log(es[recent]) - mus[recent] - b) / sig)
                S_c = 1 - norm.cdf((np.log(np.maximum(Cn, 1e-3)) - mus[recent] - b) / sig)
                yhat = np.where(revealed, yr, np.clip(S_e / np.maximum(S_c, 1e-9), 0, 1))
                use = np.ones(recent.sum(), bool)
            fr = flag[recent]
            def _m(yh, us):
                den = (yh * us).sum()
                return ((yh * us * (~fr)).sum() / den) if den > 1e-6 else ALPHA
            if method == "aci_mix":
                # 지연(드러난 라벨만, 놓침 과대) 과 편향 보정 대리(놓침 과소) 의 평균
                S_e = 1 - norm.cdf((np.log(es[recent]) - mus[recent]) / sig)
                S_c = 1 - norm.cdf((np.log(np.maximum(Cn, 1e-3)) - mus[recent]) / sig)
                ysur = np.where(revealed, yr, np.clip(S_e / np.maximum(S_c, 1e-9), 0, 1))
                m_hat = 0.5 * _m(yr.astype(float), revealed) + 0.5 * _m(ysur, np.ones(recent.sum(), bool))
            else:
                m_hat = _m(yhat, use)
            if method != "static":
                z = z - GAMMA * (m_hat - ALPHA)
            # 실제(참) 일별 놓침률
            lt = today & (ys == 1)
            daily.append(dict(day=d, theta=th, true_miss=float((~flag[lt]).mean()) if lt.sum() else np.nan,
                              flag_rate=float(flag[today].mean()), late_rate=float(ys[today].mean())))
        dl = pd.DataFrame(daily)
        late = ys == 1
        tail = days >= H_DAYS - 20
        rows.append(dict(drift="regional" if aff is not None else "uniform", delta=delta, s=s, seed=seed,
                         method=method, miss_all=float((~flag[late]).mean()),
                         miss_tail=float((~flag[late & tail]).mean()), flag_rate=float(flag.mean()),
                         late_rate=float(ys.mean()), days_over=int((dl.true_miss > ALPHA + 0.1).sum()),
                         theta_end=float(dl.theta.iloc[-1]),
                         b_mean=float(np.mean(b_trace)) if b_trace else 0.0))
    return rows


def main(out_name="rq1_delayed_aci.csv", deltas=(1.0, 1.5, 2.0, 3.0), scales=(1.0,), seeds=(0, 1, 2, 3, 4)):
    df, X, t, real_T, promised = rq1.load()
    mu = rq1.fit_generator(X, real_T, t)
    aff = X["customer_region"].astype(str).isin(["S", "NE", "CO"]).to_numpy()
    rows, t_start = [], time.time()
    for a in (None, aff):
        for delta in deltas:
            for s in scales:
                for seed in seeds:
                    rows += run(X, t, mu, promised, delta, s, seed, aff=a)
                print(f"{'regional' if a is not None else 'uniform'} delta={delta} s={s} ({time.time()-t_start:.0f}s)",
                      flush=True)
                pd.DataFrame(rows).to_csv(rq1.OUT / out_name, index=False)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    main()
