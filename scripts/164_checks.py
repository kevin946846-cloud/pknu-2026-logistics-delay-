"""심사 의견에 따른 점검: 블록 평균의 t 구간, 창을 넘는 건에서 분류기의 예측 → results/tuned/e39_*.csv. 뒤의 것은 건별 예측(outputs/e33)이 있어야 다시 만든다."""
import glob, os
import numpy as np, pandas as pd
from scipy.stats import t as T
from sklearn.metrics import roc_auc_score as A
R = "results/tuned/"; d = pd.read_csv(R + "main/e15_by_tau.csv"); rows = []
for n, b in (("olist2018", 5), ("olist2017", 3), ("boston2023", 3), ("boston", 12), ("philly", 26), ("meituan", 12)):
    g = d[d.set == n].sort_values("tau")
    for a, c in (("W", "K"), ("W", "M"), ("M", "K")):
        x = (g["auc_" + a] - g["auc_" + c]).to_numpy()
        for how, grp in (("block", np.arange(len(x)) // b),) + ((("year", g.tau.str[:4].to_numpy()),) if n in ("boston", "philly") else ()):
            m = pd.Series(x).groupby(grp).agg(["mean", "size"]); m = m[m["size"] >= m["size"].max() / 2]["mean"]; h = T.ppf(.975, len(m) - 1) * m.std() / len(m)**.5; rows.append(dict(set=n, contrast=a + c, group=how, size=b if how == "block" else 0, k=len(m), mean=m.mean(), lo=m.mean() - h, hi=m.mean() + h))
r = pd.DataFrame(rows); r.to_csv(R + "e39_t.csv", index=False); print(r.round(4).to_string())
if glob.glob("outputs/e33/*.parquet"):
    ch = pd.concat([pd.read_csv(R + f) for f in ("e33_choice.csv", "e33_choice_philly.csv")]).drop_duplicates(["set", "data", "tau"]); ch["tk"] = ch.tau.astype(str).str[:19]; out = []
    for n in ("boston", "boston2023", "philly"):
        q = []
        for f in sorted(glob.glob(f"outputs/e33/{n}__*.parquet")):
            g = pd.read_parquet(f); c = ch[(ch.set == n) & (ch.tk == str(g.tau.iat[0])[:19])].iloc[0]; p = {a: g[f"{a}_{int(c['c_' + a])}"].to_numpy(float) for a in ("W", "K", "cK", "cM")}; B = g.e.to_numpy() >= 90; y = g.y.to_numpy(); o = dict(nB=B.sum(), late=y[B].sum(), **{a: v[B].sum() for a, v in p.items()})
            o.update(inK=A(y[~B], p["W"][~B]) - A(y[~B], p["K"][~B]), incK=A(y[~B], p["W"][~B]) - A(y[~B], p["cK"][~B])); q.append(o)
        q = pd.DataFrame(q); out.append(dict(set=n, late=q.late.sum() / q.nB.sum(), **{a: q[a].sum() / q.nB.sum() for a in ("W", "K", "cK", "cM")}, in_WK=q.inK.mean(), in_WcK=q.incK.mean()))
    o = pd.DataFrame(out); o.to_csv(R + "e39_beyond_clf.csv", index=False); print(o.round(4).to_string())
