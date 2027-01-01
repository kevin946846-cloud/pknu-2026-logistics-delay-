"""방법 후보: 순위는 AFT(중도절단 포함, 시작점 보정), 확률 수준은 기간 분석(Brenner, 최근 W_P일 달력 창)에서.

hybrid_level : AFT 예측의 로짓을 한 상수 b 만큼 옮겨, 테스트 주문 전체의 평균 예측이 기간 분석의 평균 예측과
               같아지게 한다(판단 시점에 알 수 있는 값만 사용, 라벨 누출 없음). 순위(AUC)는 AFT 와 같다.
hybrid_feat  : 같은 로짓 이동을 지역(customer_region)별로 따로 한다(지역별 수준 보정) → 순위도 바뀔 수 있음.
비교: surv(AFT), period, dth, known.
"""
from __future__ import annotations

import importlib.util
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score, brier_score_loss

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("p32", HERE / "32_rq1_propC_hazard.py")
p32 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p32)
rq1 = p32.rq1


def level_shift(p, target_mean):
    z = logit(np.clip(p, 1e-6, 1 - 1e-6))
    f = lambda b: expit(z + b).mean() - target_mean
    try:
        b = brentq(f, -15, 15)
    except ValueError:
        b = 0.0
    return expit(z + b)


def hybrids(p_aft, p_per, groups):
    out = {"hybrid_level": level_shift(p_aft, p_per.mean())}
    h = np.empty_like(p_aft)
    for g in np.unique(groups):
        m = groups == g
        h[m] = level_shift(p_aft[m], p_per[m].mean())
    out["hybrid_group"] = h
    return out


def run_cell(X, t, mu, promised, delta, s, seed, aff=None):
    rng = np.random.default_rng(seed)
    t0 = (rq1.T0 - pd.Timestamp("2018-01-01")).days
    m_t = rq1.drift(t, t0, delta)
    if aff is not None:
        m_t = np.where(aff, m_t, 1.0)
    T = np.exp(mu + np.log(s) + np.log(m_t) + rq1.SIGMA * rng.standard_normal(len(t)))
    e = s * promised
    y = (T > e).astype(int)
    rq1.AFT_SCALE, rq1.SIGMA_FROM, rq1.AFT_BASE = rq1.SIGMA, "scale", "obs_median"
    region = X["customer_region"].astype(str).to_numpy()
    rows = []
    for tau in rq1.TAUS:
        tau_d = (tau - pd.Timestamp("2018-01-01")).days
        win = (t >= tau_d - rq1.W_DAYS) & (t < tau_d)
        te = (t >= tau_d) & (t < tau_d + 7)
        C = tau_d - t
        known = win & ((T <= C) | (e <= C))
        lo = np.where(T[win] <= C[win], T[win], C[win]).clip(min=0.01)
        hi = np.where(T[win] <= C[win], T[win], np.inf)
        dd = (T[win] <= C[win]).astype(int)
        Xte, yte, ete = X[te], y[te], e[te]
        Xw = X[win].reset_index(drop=True)
        Xt = Xte.reset_index(drop=True)
        preds = {"known": rq1.clf_fit_predict(X[known], y[known], Xte, seed=seed),
                 "surv": rq1.aft_fit_predict(X[win], lo, hi, Xte, ete, seed=seed),
                 "dth": p32.dth_fit_predict(Xw, lo, dd, t[win], Xt, ete, seed=seed),
                 "period": p32.dth_fit_predict(Xw, lo, dd, t[win], Xt, ete, seed=seed, period_start=tau_d - p32.W_P)}
        preds.update(hybrids(preds["surv"], preds["period"], region[te]))
        for k, p in preds.items():
            p = np.clip(p, 0, 1)
            rows.append(dict(drift="regional" if aff is not None else "uniform", delta=delta, s=s, seed=seed,
                             tau=tau.date().isoformat(), strategy=k, auc=roc_auc_score(yte, p),
                             brier=brier_score_loss(yte, p), pcoc=float(p.mean() / max(yte.mean(), 1e-6)),
                             late_rate=float(yte.mean())))
    return rows


def main(out_name="rq1_hybrid.csv", deltas=(1.0, 2.0, 3.0), scales=(0.5, 1.5), seeds=(0, 1, 2)):
    df, X, t, real_T, promised = rq1.load()
    mu = rq1.fit_generator(X, real_T, t)
    aff = X["customer_region"].astype(str).isin(["S", "NE", "CO"]).to_numpy()
    rows, t0 = [], time.time()
    for a in (None, aff):
        for delta in deltas:
            for s in scales:
                for seed in seeds:
                    rows += run_cell(X, t, mu, promised, delta, s, seed, aff=a)
                print(f"{'regional' if a is not None else 'uniform'} delta={delta} s={s} ({time.time()-t0:.0f}s)",
                      flush=True)
                pd.DataFrame(rows).to_csv(rq1.OUT / out_name, index=False)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    main()
