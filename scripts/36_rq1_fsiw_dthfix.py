"""두 가지 보강:
(1) FSIW형 기준선: 확정 여부 K 의 확률 π(x, C) 를 분류기로 추정하고 확정 표본을 1/π 로 가중 (광고 FSIW 를
    '지연 피드백 = 관측 확률 가중' 으로 옮긴 형태). 예정일 전 미확정 지연 주문은 π(K|Y=1, e>C)=0 이라
    가중으로는 복원할 수 없음(양성성 위반)을 수치로 보인다.
(2) 이산시간 생존 보정: 중도절단 주문의 마지막(부분) 구간을 '끝까지 생존' 으로 세던 것을
    보험수리식(구간의 절반 이상 관측될 때만 포함)으로 바꾸고, 구간 경계를 전체 관측 시간 분위로 잡는다.
"""
from __future__ import annotations

import importlib.util
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, brier_score_loss

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("p32", HERE / "32_rq1_propC_hazard.py")
p32 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p32)
rq1 = p32.rq1


def dth_actuarial(Xw, u, d, Xte, e_te, seed=0, n_bins=16):
    q = np.quantile(u, np.linspace(0, 1, n_bins + 1)[1:-1])
    edges = np.r_[0.0, np.unique(q), u.max() + 1e-3]
    B = len(edges) - 1
    lo_e, hi_e = edges[:-1], edges[1:]
    nb = np.clip(np.searchsorted(edges, np.minimum(u, edges[-1] - 1e-6), side="left"), 1, B)
    idx = np.repeat(np.arange(len(u)), nb)
    b = np.concatenate([np.arange(k) for k in nb])
    last = b == nb[idx] - 1
    lab = (last & (d[idx] == 1)).astype(int)
    # 중도절단 주문의 마지막 구간: 절반 이상 관측했을 때만 위험 집합에 포함
    frac_obs = (u[idx] - lo_e[b]) / (hi_e[b] - lo_e[b])
    keep = ~(last & (d[idx] == 0) & (frac_obs < 0.5))
    Xpp = Xw.iloc[idx[keep]].reset_index(drop=True).copy()
    Xpp["_bin"] = b[keep]
    m = p32._hazard_model(seed)
    m.fit(Xpp, lab[keep])
    nte = len(Xte)
    Xt = Xte.iloc[np.repeat(np.arange(nte), B)].reset_index(drop=True).copy()
    Xt["_bin"] = np.tile(np.arange(B), nte)
    h = m.predict_proba(Xt)[:, 1].reshape(nte, B).clip(1e-6, 1 - 1e-6)
    frac = np.clip((e_te[:, None] - lo_e[None, :]) / (hi_e - lo_e)[None, :], 0, 1)
    return np.exp((frac * np.log1p(-h)).sum(1))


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
        preds = {"known": rq1.clf_fit_predict(X[known], y[known], Xte, seed=seed)}
        # FSIW형: π(x, C) = P(K | x, C) 추정 후 1/π 가중
        Xc = X[win].copy()
        Xc["_C"] = C[win]
        pi = rq1.clf_fit_predict(Xc, known[win].astype(int), Xc, seed=seed)
        w = 1.0 / np.clip(pi[known[win]], 0.05, 1)
        preds["fsiw"] = rq1.clf_fit_predict(X[known], y[known], Xte, w=w, seed=seed)
        preds["surv"] = rq1.aft_fit_predict(X[win], lo, hi, Xte, ete, seed=seed)
        preds["dth"] = p32.dth_fit_predict(X[win].reset_index(drop=True), lo, dd, t[win],
                                           Xte.reset_index(drop=True), ete, seed=seed)
        preds["dth_act"] = dth_actuarial(X[win].reset_index(drop=True), lo, dd, Xte.reset_index(drop=True), ete,
                                         seed=seed)
        for k, p in preds.items():
            p = np.clip(p, 0, 1)
            rows.append(dict(drift="regional" if aff is not None else "uniform", delta=delta, s=s, seed=seed,
                             tau=tau.date().isoformat(), strategy=k, auc=roc_auc_score(yte, p),
                             brier=brier_score_loss(yte, p), pcoc=float(p.mean() / max(yte.mean(), 1e-6))))
    return rows


def main(out_name="rq1_fsiw_dthfix.csv"):
    df, X, t, real_T, promised = rq1.load()
    mu = rq1.fit_generator(X, real_T, t)
    aff = X["customer_region"].astype(str).isin(["S", "NE", "CO"]).to_numpy()
    rows, t0 = [], time.time()
    for a in (None, aff):
        for delta in (1.0, 2.0):
            for s in (0.5, 1.5):
                for seed in (0, 1, 2):
                    rows += run_cell(X, t, mu, promised, delta, s, seed, aff=a)
                print(f"{'regional' if a is not None else 'uniform'} delta={delta} s={s} ({time.time()-t0:.0f}s)",
                      flush=True)
                pd.DataFrame(rows).to_csv(rq1.OUT / out_name, index=False)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    main()
