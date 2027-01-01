"""E9 판정: docs/preregistration_E9_olist2017.md 4절 그대로 (결과 전에 작성).

P1: AUC(dth_dl) − AUC(mature) > 0 (주 가설, 이동 블록 길이 3 부트스트랩 4,000회 95% 구간)
S1: AUC(dth_dl) − AUC(known), S2: Brier(mature) − Brier(dth_dl), S3: 비용 절감(dth_dl) − 비용 절감(mature) (φ = 0.5, c = 0.05),
S4: AUC(censored) − AUC(arrived). 부 가설은 양측 부트스트랩 p 에 Holm 보정.
민감도: 판단 시점 제외 규칙 없이(제외된 판단 시점이 있으면 보고).
사용: python scripts/86_olist2017_tests.py  →  outputs/olist2017_tests.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

O = Path(__file__).resolve().parents[1] / "outputs"
PHI, C = 0.5, 0.05
rng = np.random.default_rng(2026)


def mbb(v, L=3, B=4000):
    n, k = len(v), int(np.ceil(len(v) / L))
    return np.array([v[np.concatenate([np.arange(s, min(s + L, n)) for s in rng.integers(0, n - L + 1, k)])[:n]].mean() for _ in range(B)])


def saving(y, p):
    act = PHI * p > C
    return 1 - (C * act + y * (1 - PHI * act)).mean() / y.mean()


r = pd.read_csv(O / "olist2017_prereg.csv")
auc = r.pivot_table(index="tau", columns="model", values="auc").sort_index()
bri = r.pivot_table(index="tau", columns="model", values="brier").sort_index()
pr = pd.read_parquet(O / "pred_olist2017.parquet")
sav = pr.groupby("tau").apply(lambda g: pd.Series({m: saving(g.y.to_numpy(), g[m].to_numpy()) for m in ["dth_dl", "mature"]})).sort_index()
tests = {"P1 AUC dth_dl - mature": (auc.dth_dl - auc.mature).to_numpy(),
         "S1 AUC dth_dl - known": (auc.dth_dl - auc.known).to_numpy(),
         "S2 Brier mature - dth_dl": (bri.mature - bri.dth_dl).to_numpy(),
         "S3 saving dth_dl - mature": (sav.dth_dl - sav.mature).to_numpy(),
         "S4 AUC censored - arrived": (auc.censored - auc.arrived).to_numpy()}
rows = []
for k, v in tests.items():
    bs = mbb(v)
    lo, hi = np.quantile(bs, [.025, .975])
    p = min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))
    rows.append(dict(test=k, n=len(v), mean=v.mean(), lo=lo, hi=hi, p_two_sided=p, wins=int((v > 0).sum())))
t = pd.DataFrame(rows)
sec = t[t.test.str.startswith("S")].sort_values("p_two_sided")
m = len(sec)
holm = np.maximum.accumulate([min(1, (m - i) * p) for i, p in enumerate(sec.p_two_sided)])
t.loc[sec.index, "p_holm"] = holm
t["verdict"] = np.where(t.lo > 0, "supported", np.where(t.hi < 0, "opposite", "inconclusive"))
t.loc[sec.index, "verdict"] = np.where((t.loc[sec.index, "p_holm"] < .05) & (t.loc[sec.index, "mean"] > 0), "supported",
                                       np.where((t.loc[sec.index, "p_holm"] < .05), "opposite", "not supported"))
t.to_csv(O / "olist2017_tests.csv", index=False)
print(t.round(4).to_string(index=False))
print("\nmean AUC:", auc.mean().round(3).to_dict(), "\nmean Brier:", bri.mean().round(4).to_dict(),
      "\nmedian PCOC:", r.pivot_table(index="tau", columns="model", values="pcoc").median().round(2).to_dict(),
      "\nmean late rate:", round(r.drop_duplicates("tau").late_rate.mean(), 4), "dates:", r.tau.nunique())
