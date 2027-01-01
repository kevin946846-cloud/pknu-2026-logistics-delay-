"""정보적 중도절단 민감도 (반합성, 사전 등록 외).

실제 데이터에서는 끝내 완료되지 않은 주문(취소)을 뺀다(Meituan 등). 취소가 위험과 함께 움직이면 이것은 정보적
중도절단·선택이다. 여기서는 소요시간이 길수록(관측되지 않는 잡음 포함) 취소될 확률이 높게 하고, 취소 건을
학습·테스트 모두에서 뺀 뒤 censored − arrived 차이가 유지되는지 본다.

  취소 확률 π_i = rate × 2 × rank(log T_i)/n   (평균 rate, 가장 느린 건은 2·rate)
  rate ∈ {0, 0.05, 0.15}, 시나리오: 균일 δ ∈ {1, 2}, 지역 δ = 2, s = 1, 시드 5개, 판단 4회

실행: python scripts/51_informative_censoring.py outputs/informative_censoring.csv
"""
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("rq1", HERE / "30_rq1_semisynthetic.py")
rq1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rq1)
spec34 = importlib.util.spec_from_file_location("p34", HERE / "34_rq1_hetero_drift.py")
p34 = importlib.util.module_from_spec(spec34)
spec34.loader.exec_module(p34)


def cell(X, t, mu, promised, delta, seed, rate, mask):
    rng = np.random.default_rng(seed)
    t0 = (rq1.T0 - pd.Timestamp("2018-01-01")).days
    eps = rq1.SIGMA * rng.standard_normal(len(t))
    dr = rq1.drift(t, t0, delta)
    if mask is not None:
        dr = np.where(mask, dr, 1.0)
    T = np.exp(mu + np.log(dr) + eps)
    e = promised.astype(float)
    y = (T > e).astype(int)
    rank = pd.Series(np.log(T)).rank(pct=True).to_numpy()
    keep = rng.random(len(T)) >= rate * 2 * rank  # 취소 건 제외
    rows = []
    for tau in rq1.TAUS:
        tau_d = (tau - pd.Timestamp("2018-01-01")).days
        win = keep & (t >= tau_d - rq1.W_DAYS) & (t < tau_d)
        te = keep & (t >= tau_d) & (t < tau_d + 7)
        C = tau_d - t
        arrived = win & (T <= C)
        known = win & ((T <= C) | (e <= C))
        lo = np.where(T[win] <= C[win], T[win], C[win]).clip(min=0.01)
        hi = np.where(T[win] <= C[win], T[win], np.inf)
        preds = {"survival": rq1.aft_fit_predict(X[win], lo, hi, X[te], e[te], seed=seed),
                 "survival_complete": rq1.aft_fit_predict(X[arrived], T[arrived], T[arrived], X[te], e[te], seed=seed),
                 "known": rq1.clf_fit_predict(X[known], y[known], X[te], seed=seed)}
        for k, p in preds.items():
            rows.append(dict(tau=tau.date().isoformat(), strategy=k, auc=roc_auc_score(y[te], p),
                             brier=brier_score_loss(y[te], np.clip(p, 0, 1)), pcoc=float(np.mean(p) / y[te].mean()),
                             cancel_share=float(1 - keep.mean())))
    return rows


def main(out, seeds=(0, 1, 2, 3, 4)):
    rq1.AFT_BASE = "obs_median"
    df, X, t, real_T, promised = rq1.load()
    mu = rq1.fit_generator(X, real_T, t)
    regions, _ = p34.pick_affected(X)
    aff = X["customer_region"].astype(str).isin(regions).to_numpy()
    rows, t0 = [], time.time()
    for scen, delta, mask in (("uniform", 1.0, None), ("uniform", 2.0, None), ("regional", 2.0, aff)):
        for rate in (0.0, 0.05, 0.15):
            for seed in seeds:
                for r in cell(X, t, mu, promised, delta, seed, rate, mask):
                    rows.append({**r, "scenario": scen, "delta": delta, "rate": rate, "seed": seed})
            print(f"{scen} δ={delta} rate={rate} ({time.time()-t0:.0f}s)", flush=True)
            pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == "__main__":
    main(sys.argv[1])
