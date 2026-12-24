"""RQ1 명제 C 검증 + 딥리서치 G 기준선 추가.

명제 C: 달력 드리프트(주문 시각에 따라 소요시간이 늘어남)가 있으면 T ⊥ C | X 가 깨진다
(최근 주문일수록 C 가 짧고 T 도 길다). 주문 시각 t 를 피처로 넣으면 조건부 독립이 회복되어
중도절단 우도가 일치 추정이 된다 → 같은 AFT 안에서 '중도절단 포함 − 도착만' 이득이 커져야 한다.

전략 (30번 생성기·판단 시점·평가 그대로, AFT 척도는 참 잡음 척도에 맞춤):
    known / known_t           : 확정 표본 분류 (t 피처 없음 / 있음)
    mature                    : 예정일이 지난 주문만 (G의 Mature-Only 하한 기준점)
    surv / surv_t             : AFT, 중도절단 포함
    surv_complete / _t        : AFT, 도착 주문만 (중도절단 효과 분해용)
    dth / dth_t               : 이산시간 생존(person-period, LightGBM 위험 분류)  [G 기준선 4]
    period                    : Brenner 기간 분석형 좌절단 이산시간 생존(최근 W_P 일 달력 창) [G 기준선 5]
지표: AUC, Brier, PCOC(= 평균 예측 / 실제 지연률, 1 이 이상적)
"""
from __future__ import annotations

import importlib.util
import time
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, brier_score_loss

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("rq1", HERE / "30_rq1_semisynthetic.py")
rq1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rq1)

N_BINS = 16
W_P = 21  # 기간 분석 달력 창(일)
USE_T = True  # False 면 _t 변형(주문 시각 피처) 생략


def _hazard_model(seed):
    return lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=50,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1,
                              random_state=seed)


def dth_fit_predict(Xw, u, d, tw, Xte, e_te, seed=0, period_start=None):
    """이산시간 생존. u=관측 시간(min(T,C)), d=도착 여부, tw=주문 시각(달력).
    period_start 가 주어지면 달력 구간 [period_start, τ) 과 겹치는 위험 행만 학습(Brenner 기간 분석)."""
    q = np.quantile(u[d == 1], np.linspace(0, 1, N_BINS + 1)[1:-1])
    edges = np.r_[0.0, np.unique(q), max(u.max(), q.max()) + 1e-3]
    B = len(edges) - 1
    lo_e, hi_e = edges[:-1], edges[1:]
    # person-period 확장: 행 = (주문 i, 구간 b) with lo_b < u_i
    nb = np.searchsorted(edges, np.minimum(u, edges[-1] - 1e-6), side="left")  # u 가 속한 구간 인덱스+1 (lo<u<=hi)
    nb = np.clip(nb, 1, B)
    idx = np.repeat(np.arange(len(u)), nb)
    b = np.concatenate([np.arange(k) for k in nb])
    lab = ((b == nb[idx] - 1) & (d[idx] == 1)).astype(int)
    keep = np.ones(len(idx), bool)
    if period_start is not None:
        end_cal = tw[idx] + np.minimum(hi_e[b], u[idx])
        keep = end_cal > period_start
    Xpp = Xw.iloc[idx[keep]].reset_index(drop=True).copy()
    Xpp["_bin"] = b[keep]
    m = _hazard_model(seed)
    m.fit(Xpp, lab[keep])
    # 예측: 각 테스트 주문의 P(T > e) = Π_{b} (1-h_b)^{frac_b}
    nte = len(Xte)
    Xt = Xte.iloc[np.repeat(np.arange(nte), B)].reset_index(drop=True).copy()
    Xt["_bin"] = np.tile(np.arange(B), nte)
    h = m.predict_proba(Xt)[:, 1].reshape(nte, B).clip(1e-6, 1 - 1e-6)
    width = hi_e - lo_e
    frac = np.clip((e_te[:, None] - lo_e[None, :]) / width[None, :], 0, 1)  # 마지막 구간 이후는 외삽하지 않음
    logS = (frac * np.log1p(-h)).sum(1)
    return np.exp(logS)


def run_cell(X, t, mu, promised, delta, s, seed, noise="normal", resid=None, sig_true=0.45):
    rng = np.random.default_rng(seed)
    t0 = (rq1.T0 - pd.Timestamp("2018-01-01")).days
    eps = rq1.SIGMA * rng.standard_normal(len(t)) if noise == "normal" else rng.choice(resid, len(t))
    T = np.exp(mu + np.log(s) + np.log(rq1.drift(t, t0, delta)) + eps)
    e = s * promised
    y = (T > e).astype(int)
    Xt_all = X.copy()
    Xt_all["_t"] = t
    rq1.AFT_SCALE = sig_true
    rq1.SIGMA_FROM = "scale"
    rows = []
    for tau in rq1.TAUS:
        tau_d = (tau - pd.Timestamp("2018-01-01")).days
        win = (t >= tau_d - rq1.W_DAYS) & (t < tau_d)
        te = (t >= tau_d) & (t < tau_d + 7)
        C = tau_d - t
        arrived = win & (T <= C)
        known = win & ((T <= C) | (e <= C))
        mature = win & (e <= C)
        yte, ete = y[te], e[te]
        lo = np.where(T[win] <= C[win], T[win], C[win]).clip(min=0.01)
        hi = np.where(T[win] <= C[win], T[win], np.inf)
        u = lo
        dd = (T[win] <= C[win]).astype(int)
        preds = {}
        for tag, XX in ((("", X), ("_t", Xt_all)) if USE_T else (("", X),)):
            Xte = XX[te]
            preds["known" + tag] = rq1.clf_fit_predict(XX[known], y[known], Xte, seed=seed)
            preds["surv" + tag] = rq1.aft_fit_predict(XX[win], lo, hi, Xte, ete, seed=seed)
            preds["surv_complete" + tag] = rq1.aft_fit_predict(XX[arrived], T[arrived], T[arrived], Xte, ete,
                                                               seed=seed)
            preds["dth" + tag] = dth_fit_predict(XX[win].reset_index(drop=True), u, dd, t[win],
                                                 Xte.reset_index(drop=True), ete, seed=seed)
        preds["mature"] = rq1.clf_fit_predict(X[mature], y[mature], X[te], seed=seed)
        preds["period"] = dth_fit_predict(X[win].reset_index(drop=True), u, dd, t[win],
                                          X[te].reset_index(drop=True), ete, seed=seed,
                                          period_start=tau_d - W_P)
        base = dict(noise=noise, delta=delta, s=s, seed=seed, tau=tau.date().isoformat(),
                    late_rate_test=float(yte.mean()), n_unres=int((win & ~known).sum()),
                    n_test=int(te.sum()))
        for k, p in preds.items():
            p = np.clip(p, 0, 1)
            rows.append({**base, "strategy": k, "auc": roc_auc_score(yte, p),
                         "brier": brier_score_loss(yte, p), "mean_pred": float(p.mean()),
                         "pcoc": float(p.mean() / max(yte.mean(), 1e-6))})
    return rows


def main(deltas=(1.0, 2.0), scales=(0.5, 1.5), seeds=(0, 1, 2), noises=("normal", "empirical"),
         out_name="rq1_propC_raw.csv"):
    df, X, t, real_T, promised = rq1.load()
    mu = rq1.fit_generator(X, real_T, t)
    pre = t < 31
    resid = np.log(real_T[pre]) - mu[pre]
    resid = resid - np.median(resid)
    sig_emp = float(np.std(resid))
    print(f"empirical resid sd={sig_emp:.3f}", flush=True)
    rows = []
    t_start = time.time()
    for noise in noises:
        sig = rq1.SIGMA if noise == "normal" else sig_emp
        for delta in deltas:
            for s in scales:
                for seed in seeds:
                    rows += run_cell(X, t, mu, promised, delta, s, seed, noise=noise, resid=resid, sig_true=sig)
                print(f"{noise} delta={delta} s={s} done ({time.time()-t_start:.0f}s)", flush=True)
                pd.DataFrame(rows).to_csv(rq1.OUT / out_name, index=False)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    main()
