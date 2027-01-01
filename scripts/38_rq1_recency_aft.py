"""방법 후보 (b): 최근 가중 AFT. 전 기간 데이터를 쓰되 관측 가중 w = exp(-(τ - t_end)/h) 로 최근 달력 정보를 더 반영.
t_end = 주문의 관측 끝 달력 시각(도착 시각 또는 τ). 배송 중 주문은 t_end = τ 라 가중 1 → 중도절단 정보가 커짐.
h ∈ {7, 14, 28} 일. 비교: surv(가중 없음), known. 37번과 같은 생성기·격자.
"""
from __future__ import annotations

import importlib.util
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import norm
from sklearn.metrics import roc_auc_score, brier_score_loss

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("p32", HERE / "32_rq1_propC_hazard.py")
p32 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p32)
rq1 = p32.rq1
WEIGHT_BY = "end"  # "end": 관측 끝 시각(12/24 첫 실행, T 와 얽혀 편향) / "cohort": 주문 시각


def aft_weighted(Xtr, lo, hi, w, Xte, e_te, scale, seed):
    dtr = xgb.DMatrix(Xtr, enable_categorical=True, weight=w)
    dtr.set_float_info("label_lower_bound", lo)
    dtr.set_float_info("label_upper_bound", hi)
    obs = np.isfinite(hi)
    params = dict(objective="survival:aft", aft_loss_distribution="normal", aft_loss_distribution_scale=scale,
                  tree_method="hist", learning_rate=0.05, max_depth=5, min_child_weight=10, subsample=0.8,
                  colsample_bytree=0.8, seed=seed, nthread=2,
                  base_score=float(np.exp(np.median(np.log(lo[obs])))))
    b = xgb.train(params, dtr, num_boost_round=300)
    mu = b.predict(xgb.DMatrix(Xte, enable_categorical=True), output_margin=True)
    return 1 - norm.cdf((np.log(e_te) - mu) / scale)


def run_cell(X, t, mu, promised, delta, s, seed, aff=None, hs=(7, 14, 28)):
    rng = np.random.default_rng(seed)
    t0 = (rq1.T0 - pd.Timestamp("2018-01-01")).days
    m_t = rq1.drift(t, t0, delta)
    if aff is not None:
        m_t = np.where(aff, m_t, 1.0)
    T = np.exp(mu + np.log(s) + np.log(m_t) + rq1.SIGMA * rng.standard_normal(len(t)))
    e = s * promised
    y = (T > e).astype(int)
    rows = []
    for tau in rq1.TAUS:
        tau_d = (tau - pd.Timestamp("2018-01-01")).days
        win = (t >= tau_d - rq1.W_DAYS) & (t < tau_d)
        te = (t >= tau_d) & (t < tau_d + 7)
        C = tau_d - t
        arrived = T[win] <= C[win]
        lo = np.where(arrived, T[win], C[win]).clip(min=0.01)
        hi = np.where(arrived, T[win], np.inf)
        t_end = t[win] + lo
        Xte, yte, ete = X[te], y[te], e[te]
        preds = {"surv": aft_weighted(X[win], lo, hi, np.ones(win.sum()), Xte, ete, rq1.SIGMA, seed)}
        for h in hs:
            w = np.exp(-(tau_d - t_end) / h) if WEIGHT_BY == "end" else np.exp(-(tau_d - t[win]) / h)
            preds[f"surv_rw{h}"] = aft_weighted(X[win], lo, hi, w, Xte, ete, rq1.SIGMA, seed)
        for k, p in preds.items():
            rows.append(dict(drift="regional" if aff is not None else "uniform", delta=delta, s=s, seed=seed,
                             tau=tau.date().isoformat(), strategy=k, auc=roc_auc_score(yte, p),
                             brier=brier_score_loss(yte, p), pcoc=float(p.mean() / max(yte.mean(), 1e-6))))
    return rows


def main(out_name="rq1_recency_aft.csv", deltas=(1.0, 2.0, 3.0), scales=(0.5, 1.5), seeds=(0, 1, 2)):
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
