"""E42 차이의 임의효과 평균(일곱 데이터, 출처 다섯; 164번과 같은 Hartung-Knapp 식) → results/tuned/e42_meta.csv. 결과를 본 뒤 더한 요약이다."""
import numpy as np, pandas as pd
from scipy.stats import t as T
def pm_tau2(y, se):  # Paule-Mandel: 정밀도가 크게 다른 자료에서 DerSimonian-Laird 보다 덜 작게 나온다(E49)
    from scipy.optimize import brentq
    q = lambda t: (lambda w: (w * (y - (w * y).sum() / w.sum())**2).sum() - len(y) + 1)(1 / (se**2 + t)); return brentq(q, 0, 10 * np.var(y) + 1e-6) if q(0) > 0 else 0.


def hk(y, se):
    w = 1 / se**2; mu = (w * y).sum() / w.sum(); Q = (w * (y - mu)**2).sum(); n = len(y); t2 = pm_tau2(y, se); w = 1 / (se**2 + t2); mu = (w * y).sum() / w.sum(); h = T.ppf(.975, n - 1) * np.sqrt((w * (y - mu)**2).sum() / (n - 1) / w.sum()); return mu, mu - h, mu + h
r = pd.read_csv("results/tuned/e42_summary.csv", index_col=0).drop("dc"); out = []
for k in ("cKw-cK", "cM-cKw", "cImp-cK", "cImp-cM", "W-cImp"):
    y, se = r[k], (r[k + "_hi"] - r[k + "_lo"]) / 3.92; g = pd.Series({"boston": "b", "boston2023": "b", "olist2018": "o", "olist2017": "o"}).reindex(y.index); g = g.where(g.notna(), y.index); w = 1 / se**2; ys, ss = (w * y).groupby(g).sum() / w.groupby(g).sum(), w.groupby(g).sum()**-.5
    for u, a, b in (("data set", y, se), ("source", ys, ss)): out.append(dict(contrast=k, unit=u, k=len(a), **dict(zip(("mean", "lo", "hi"), hk(a.to_numpy(), b.to_numpy())))))
o = pd.DataFrame(out); o.to_csv("results/tuned/e42_meta.csv", index=False); print(o.round(4).to_string())
