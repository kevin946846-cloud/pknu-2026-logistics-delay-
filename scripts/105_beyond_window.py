"""사후 점검 둘. (1) 약속이 학습 창보다 긴 건(e >= L)에서 네 표본의 평균 예측과 실제 지연률: 따름정리 1 의 예측값은 K, D 에서 0.
(2) 창 안의 건에서 관측 축소비 K/M 과 이론의 하한 G(e)(C 균등이면 1 - e/L; LaDe 는 표본의 n_M/n_W).
출력: results/followup/e15_beyond.csv"""
import glob
import numpy as np, pandas as pd
L = dict(boston=90, boston2023=90, philly=90, meituan=120, olist2017=90, lade=24)
R = []
for n, l in L.items():
    a, b = [], []
    for f in sorted(glob.glob(f"outputs/e15/{n}__*.parquet")):
        d = pd.read_parquet(f)
        if "W" not in d:
            d["W"] = np.nan
        x, z = d[d.e >= l], d[d.e < l]
        if len(x) >= 20:
            a.append([len(x), x.y.mean(), x.M.mean(), x.K.mean(), x.D.mean()])
        g = d.n_M.iat[0] / d.n_W.iat[0] if n == "lade" else None
        m = z.M.mean()
        b.append([z.K.mean() / m, g if g else (z.M * (1 - z.e / l)).mean() / m])
    a, b = pd.DataFrame(a, columns=["n", "late", "M", "K", "D"]), pd.DataFrame(b, columns=["obs", "bound"])
    r = {"set": n, "taus_beyond": len(a), "ratio_KM_obs": b.obs.mean(), "ratio_KM_bound": b.bound.mean(), "share_below_bound": (b.obs < b.bound).mean()}
    if len(a):
        r |= {"n_beyond": int(a.n.sum()), **{c + "_beyond": np.average(a[c], weights=a.n) for c in ("late", "M", "K", "D")}}
    R.append(r)
import importlib.util
from sklearn.metrics import roc_auc_score
q = importlib.util.spec_from_file_location("s100", "scripts/100_e15_summary.py"); S = importlib.util.module_from_spec(q); q.loader.exec_module(S)
D = S.load()  # 전체 창 예측(W) 포함
for r in R:
    d = D[r["set"]]; x = d[d.e >= L[r["set"]]]
    r["W_beyond"] = x.W.mean() if len(x) else np.nan
    for c in "WM":
        v = [roc_auc_score(g.y, g[c]) for _, g in x.groupby(["data", "tau"]) if min(g.y.sum(), (1 - g.y).sum()) >= 5]
        r["auc_" + c + "_beyond"], r["n_auc"] = (np.mean(v) if v else np.nan), len(v)
r = pd.DataFrame(R); r.to_csv("results/followup/e15_beyond.csv", index=False); print(r.round(3).to_string())
