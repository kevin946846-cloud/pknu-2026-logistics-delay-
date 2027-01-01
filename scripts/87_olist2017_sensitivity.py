"""E9 사후 민감도(등록 문서 6절, 등록된 판정과 별도): 블록 길이 6·13, 분기별 P1. → outputs/olist2017_sensitivity.csv"""
from pathlib import Path
import numpy as np
import pandas as pd

O = Path(__file__).resolve().parents[1] / "outputs"
rng = np.random.default_rng(2026)


def mbb(v, L, B=4000):
    n, k = len(v), int(np.ceil(len(v) / L))
    return np.array([v[np.concatenate([np.arange(s, min(s + L, n)) for s in rng.integers(0, n - L + 1, k)])[:n]].mean() for _ in range(B)])


r = pd.read_csv(O / "olist2017_prereg.csv")
auc = r.pivot_table(index="tau", columns="model", values="auc").sort_index()
bri = r.pivot_table(index="tau", columns="model", values="brier").sort_index()
T = {"P1": auc.dth_dl - auc.mature, "S1": auc.dth_dl - auc.known, "S2": bri.mature - bri.dth_dl,
     "S4": auc.censored - auc.arrived, "censored - mature (exploratory)": auc.censored - auc.mature,
     "dth_dl - censored (exploratory)": auc.dth_dl - auc.censored}
rows = []
for k, v in T.items():
    for L in (3, 6, 13):
        lo, hi = np.quantile(mbb(v.to_numpy(), L), [.025, .975])
        rows.append(dict(test=k, block=L, mean=v.mean(), lo=lo, hi=hi))
q = pd.PeriodIndex(pd.to_datetime(auc.index), freq="Q").astype(str)
for qq, v in (auc.dth_dl - auc.mature).groupby(q):
    rows.append(dict(test=f"P1 {qq}", block=np.nan, mean=v.mean(), lo=np.nan, hi=np.nan, n=len(v)))
out = pd.DataFrame(rows)
out.to_csv(O / "olist2017_sensitivity.csv", index=False)
print(out.round(4).to_string(index=False))
