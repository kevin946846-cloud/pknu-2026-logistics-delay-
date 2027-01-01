"""E13 예측의 운영 가치 구간(docs/plan_E13_value_zone.md, 등록 외 탐색). 저장된 건별 예측만 쓴다.
출력: results/followup/e13_value_zone.csv
"""
import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr
from sklearn.metrics import roc_auc_score, roc_curve

PHI, CS = 0.5, [0.02, 0.05, 0.1, 0.2]
SRC = {"boston": ("outputs/pred_all_boston.parquet", "dth_dl"),
       "boston2023": ("outputs/pred_boston2023.parquet", "dth_dl"),
       "meituan": ("outputs/pred_dth_meituan.parquet", "dth_dl"),
       "olist2018": ("outputs/pred_dth_olist.parquet", "dth_dl"),
       "olist2017": ("outputs/pred_olist2017.parquet", "dth_dl"),
       "philly": ("outputs/pred_philly.parquet", "dth_dl"),
       "lade": ("outputs/pred_lade_dth_dl.parquet", "dth_dl")}


def v_bin(pi, auc, c):
    d = np.sqrt(2) * norm.ppf(auc)
    k = np.log(c * (1 - pi) / ((PHI - c) * pi))
    r = (PHI - c) * norm.cdf(d / 2 - k / d) - c * (1 - pi) / pi * norm.cdf(-d / 2 - k / d)
    return r - max(0.0, (PHI * pi - c) / pi)


rows = []
for name, (f, col) in SRC.items():
    d = pd.read_parquet(f, columns=["y", col]).dropna()
    y, p = d.y.to_numpy().astype(int), d[col].to_numpy()
    pi, auc = y.mean(), roc_auc_score(y, p)
    fpr, tpr, _ = roc_curve(y, p)
    for c in CS:
        triv = max(0.0, (PHI * pi - c) / pi)
        v_obs = np.max((PHI - c) * tpr - c * (1 - pi) / pi * fpr) - triv
        a = PHI * p > c
        real = ((PHI - c) * (a & (y == 1)).sum() / y.sum() - c * (1 - pi) / pi * (a & (y == 0)).sum() / (1 - y).sum())
        rows.append(dict(data=name, n=len(y), late_rate=pi, auc=auc, pcoc=p.mean() / pi, c=c, trivial=triv,
                         V_bin=v_bin(pi, auc, c), V_obs=v_obs, V_real=real - triv, calib_cost=v_obs - (real - triv),
                         intervene_share=a.mean()))
r = pd.DataFrame(rows)
r.to_csv("results/followup/e13_value_zone.csv", index=False)
print(r.round(4).to_string(index=False))
rho = spearmanr(r.V_bin, r.V_obs)[0]
z = r[r.V_bin < 0.005]
print(f"Q1 Spearman(V_bin, V_obs) = {rho:.3f} over {len(r)} cells; MAE = {np.abs(r.V_bin - r.V_obs).mean():.4f}")
print(f"Q2 cells with V_bin < 0.005: {len(z)}, of which V_obs < 0.01: {(z.V_obs < 0.01).sum()}")

# 판단 시점별 값(결과를 본 뒤 추가한 기술 통계, 판정 없음): 확률 임계 정책의 절감률과 두 자명 정책 중 나은 쪽.
c = 0.05
per = []
for name, (f, col) in SRC.items():
    d = pd.read_parquet(f, columns=["tau", "y", col]).dropna()
    for tau, x in d.groupby("tau"):
        pi = x.y.mean()
        if pi == 0:
            continue
        a = PHI * x[col] > c
        model = 1 - (c * a + x.y * (1 - PHI * a)).mean() / pi
        per.append(dict(data=name, tau=tau, late_rate=pi, model=model, all=(PHI * pi - c) / pi))
p = pd.DataFrame(per)
p["best_trivial"] = p["all"].clip(lower=0)
p.to_csv("results/followup/e13_per_date.csv", index=False)
print(p.groupby("data")[["late_rate", "model", "all", "best_trivial"]].mean().round(4))
