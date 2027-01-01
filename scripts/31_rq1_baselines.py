"""RQ1 기준선 확장: 광고·공급망 지연 라벨 문헌의 대표 방식을 같은 반합성 조건에 넣는다.

추가 전략 (30번 스크립트의 생성기·판단 시점·평가 그대로):
    naive_all   : 창 안 모든 주문, 아직 확정 안 된 주문은 '정시(0)'로 간주 (광고의 가짜 음성 문제)
    pseudo      : known 모델로 미확정 주문의 지연 확률 p 를 매기고, 미확정 주문을 (1, 가중 p) + (0, 가중 1-p)
                  로 넣어 다시 학습 (Hao 외 2026 류의 의사 라벨 자기학습, 1회)
    pseudo_cond : pseudo 와 같되 p 를 '판단 시점까지 도착하지 않았다'는 정보로 갱신
                  p' = P(T>e | T>C) 를 생존모델 없이 known 분류기 + 경과일 피처로 근사하지 않고,
                  생존모델(AFT)의 S(e)/S(C) 로 계산 → 생존 정보를 분류기로 증류
FSIW 는 우리 문제에서 '지연 = 예정일까지 결정적으로 관측'이라 관측 확률이 0/1 이 되어 그대로 쓸 수 없다
(지연 분포가 x 와 독립이라는 가정도 깨짐). 그래서 naive_all 과 pseudo 로 대표한다.
"""
from __future__ import annotations

import importlib.util
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
import xgboost as xgb
from sklearn.metrics import roc_auc_score, brier_score_loss

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("rq1", HERE / "30_rq1_semisynthetic.py")
rq1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rq1)


def aft_mu_sigma(Xtr, lo, hi, Xpred_list, seed=0):
    dtr = xgb.DMatrix(Xtr, enable_categorical=True)
    dtr.set_float_info("label_lower_bound", lo)
    dtr.set_float_info("label_upper_bound", hi)
    params = dict(objective="survival:aft", aft_loss_distribution="normal",
                  aft_loss_distribution_scale=1.0, tree_method="hist", learning_rate=0.05,
                  max_depth=5, min_child_weight=10, subsample=0.8, colsample_bytree=0.8, seed=seed)
    b = xgb.train(params, dtr, num_boost_round=300)
    mu_tr = b.predict(dtr, output_margin=True)
    obs = np.isfinite(hi)
    sig = max(np.std(np.log(lo[obs]) - mu_tr[obs]), 0.05)
    return [b.predict(xgb.DMatrix(Xp, enable_categorical=True), output_margin=True) for Xp in Xpred_list], sig


def run_cell(X, t, mu, promised, delta, s, seed, noise="normal", resid=None):
    rng = np.random.default_rng(seed)
    t0 = (rq1.T0 - pd.Timestamp("2018-01-01")).days
    eps = rq1.SIGMA * rng.standard_normal(len(t)) if noise == "normal" else rng.choice(resid, len(t))
    T = np.exp(mu + np.log(s) + np.log(rq1.drift(t, t0, delta)) + eps)
    e = s * promised
    y = (T > e).astype(int)
    rows = []
    for tau in rq1.TAUS:
        tau_d = (tau - pd.Timestamp("2018-01-01")).days
        win = (t >= tau_d - rq1.W_DAYS) & (t < tau_d)
        te = (t >= tau_d) & (t < tau_d + 7)
        C = tau_d - t
        known = win & ((T <= C) | (e <= C))
        unres = win & ~known
        Xte, yte, ete = X[te], y[te], e[te]
        preds = {}
        # naive_all: 지금까지 관측된 라벨(미확정 = 0)
        y_obs = np.where(known, y, 0)
        preds["naive_all"] = rq1.clf_fit_predict(X[win], y_obs[win], Xte, seed=seed)
        # known 모델 (기준) 과 미확정 주문 예측
        p_known_te = rq1.clf_fit_predict(X[known], y[known], Xte, seed=seed)
        p_unres = rq1.clf_fit_predict(X[known], y[known], X[unres], seed=seed)
        preds["known"] = p_known_te
        Xk, yk = X[known], y[known]
        Xu = X[unres]
        Xa = pd.concat([Xk, Xu, Xu], ignore_index=True)
        ya = np.r_[yk, np.ones(len(Xu)), np.zeros(len(Xu))]
        wa = np.r_[np.ones(len(Xk)), p_unres, 1 - p_unres]
        preds["pseudo"] = rq1.clf_fit_predict(Xa, ya, Xte, w=wa, seed=seed)
        # pseudo_cond: 생존모델로 '아직 안 옴'을 반영한 조건부 확률을 의사 라벨로
        lo = np.where(T[win] <= C[win], T[win], C[win]).clip(min=0.01)
        hi = np.where(T[win] <= C[win], T[win], np.inf)
        (mu_te, mu_u), sig = aft_mu_sigma(X[win], lo, hi, [Xte, Xu], seed=seed)
        S = lambda m, x: 1 - norm.cdf((np.log(x) - m) / sig)  # noqa: E731
        pc = np.clip(S(mu_u, e[unres]) / np.clip(S(mu_u, C[unres].clip(min=0.01)), 1e-6, None), 0, 1)
        wa2 = np.r_[np.ones(len(Xk)), pc, 1 - pc]
        preds["pseudo_cond"] = rq1.clf_fit_predict(Xa, ya, Xte, w=wa2, seed=seed)
        preds["survival"] = S(mu_te, ete)
        base = dict(noise=noise, delta=delta, s=s, seed=seed, tau=tau.date().isoformat(),
                    late_rate_test=float(yte.mean()), n_unres=int(unres.sum()))
        for k, p in preds.items():
            rows.append({**base, "strategy": k, "auc": roc_auc_score(yte, p),
                         "brier": brier_score_loss(yte, np.clip(p, 0, 1)), "mean_pred": float(np.mean(p))})
    return rows


def main(deltas=(1.0, 1.5, 2.0), scales=(0.5, 1.0, 1.5), seeds=(0, 1, 2), noises=("normal", "empirical"),
         out_name="rq1_baselines_raw.csv"):
    df, X, t, real_T, promised = rq1.load()
    mu = rq1.fit_generator(X, real_T, t)
    pre = t < 31
    resid = np.log(real_T[pre]) - mu[pre]
    resid = resid - np.median(resid)
    rows = []
    t_start = time.time()
    for noise in noises:
        for delta in deltas:
            for s in scales:
                for seed in seeds:
                    rows += run_cell(X, t, mu, promised, delta, s, seed, noise=noise, resid=resid)
                print(f"{noise} delta={delta} s={s} done ({time.time()-t_start:.0f}s)", flush=True)
                pd.DataFrame(rows).to_csv(rq1.OUT / out_name, index=False)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    main()
