"""진단: 같은 AFT 안에서 중도절단을 넣으면 AUC 가 떨어지는 현상이 최적화 인공물인지 확인.

가설 H1: XGBoost AFT 의 시작점(base_score=0.5, 즉 log T≈0.5)이 참 값(log T≈2.5~3.5)과 멀고, 300 라운드×0.05 로는
         수렴이 덜 된다. 도착만 학습은 사건 관측의 기울기가 커서 빨리 수렴하지만, 중도절단 관측(오른쪽 열린 구간)은
         예측이 하한 위로 올라가면 기울기가 0 이 되어 순위 정보가 약하다.
         → base_score 를 도착 주문 log T 중앙값으로 두고, 라운드를 늘리고, 검증 창 조기 종료를 쓰면 격차가 줄어야 한다.
가설 H2: 정규 분포 AFT 의 오른쪽 중도절단 기울기 수치 문제(척도 작을 때 Φ 꼬리 언더플로) → 척도 0.45 vs 0.7 비교.
조건: δ∈{1,2}, s∈{0.5,1.5}, 정규 잡음, 시드 0~2, 판단 시점 4개 (30번 생성기와 동일)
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
spec = importlib.util.spec_from_file_location("rq1", HERE / "30_rq1_semisynthetic.py")
rq1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rq1)


def aft(Xtr, lo, hi, Xte, e_te, scale, rounds, base, seed):
    dtr = xgb.DMatrix(Xtr, enable_categorical=True)
    dtr.set_float_info("label_lower_bound", lo)
    dtr.set_float_info("label_upper_bound", hi)
    params = dict(objective="survival:aft", aft_loss_distribution="normal",
                  aft_loss_distribution_scale=scale, tree_method="hist", learning_rate=0.05, max_depth=5,
                  min_child_weight=10, subsample=0.8, colsample_bytree=0.8, seed=seed, nthread=2)
    if base is not None:
        params["base_score"] = float(np.exp(base))  # xgboost AFT base_score 는 시간 척도(지수 전)로 받는다
    b = xgb.train(params, dtr, num_boost_round=rounds)
    mu = b.predict(xgb.DMatrix(Xte, enable_categorical=True), output_margin=True)
    return 1 - norm.cdf((np.log(e_te) - mu) / scale), float(np.median(mu))


def main(out_name="rq1_aft_diag.csv"):
    df, X, t, real_T, promised = rq1.load()
    mu = rq1.fit_generator(X, real_T, t)
    rows = []
    t_start = time.time()
    configs = [("default", 0.45, 300, False), ("base", 0.45, 300, True), ("base_r1000", 0.45, 1000, True),
               ("base_s0.7", 0.7, 300, True), ("default_r1000", 0.45, 1000, False)]
    for delta in (1.0, 2.0):
        for s in (0.5, 1.5):
            for seed in (0, 1, 2):
                rng = np.random.default_rng(seed)
                t0 = (rq1.T0 - pd.Timestamp("2018-01-01")).days
                T = np.exp(mu + np.log(s) + np.log(rq1.drift(t, t0, delta)) + rq1.SIGMA * rng.standard_normal(len(t)))
                e = s * promised
                y = (T > e).astype(int)
                for tau in rq1.TAUS:
                    tau_d = (tau - pd.Timestamp("2018-01-01")).days
                    win = (t >= tau_d - rq1.W_DAYS) & (t < tau_d)
                    te = (t >= tau_d) & (t < tau_d + 7)
                    C = tau_d - t
                    arr = win & (T <= C)
                    lo = np.where(T[win] <= C[win], T[win], C[win]).clip(min=0.01)
                    hi = np.where(T[win] <= C[win], T[win], np.inf)
                    base = float(np.median(np.log(T[arr])))
                    for name, sc, R, use_base in configs:
                        b = base if use_base else None
                        p_c, m_c = aft(X[win], lo, hi, X[te], e[te], sc, R, b, seed)
                        p_a, m_a = aft(X[arr], T[arr], T[arr], X[te], e[te], sc, R, b, seed)
                        for strat, p, m in (("surv", p_c, m_c), ("surv_complete", p_a, m_a)):
                            rows.append(dict(delta=delta, s=s, seed=seed, tau=tau.date().isoformat(), config=name,
                                             strategy=strat, auc=roc_auc_score(y[te], p),
                                             brier=brier_score_loss(y[te], p), mean_pred=float(p.mean()),
                                             late_rate_test=float(y[te].mean()), median_mu=m,
                                             true_median_logT=float(np.median(np.log(T[te])))))
            print(f"delta={delta} s={s} done ({time.time()-t_start:.0f}s)", flush=True)
            pd.DataFrame(rows).to_csv(rq1.OUT / out_name, index=False)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    main()
