"""E27 요약 → results/followup/e27_summary.csv, e27_window.csv"""
import glob, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score as A
rng = np.random.default_rng(20261226)
def boot(x, b=3, B=4000):
    x = np.asarray(x, float); n = len(x); k = int(np.ceil(n / b)); s = rng.integers(0, n - b + 1, (B, k)); v = x[(s[..., None] + np.arange(b)).reshape(B, -1)[:, :n]].mean(1); return x.mean(), *np.quantile(v, [.025, .975])
o = []
for n in ("olist2017", "meituan"):
    d = pd.read_csv(f"results/followup/e27_incomplete_{n}.csv"); r = dict(set=n, n=len(d), share=(d.n_inc / d.n_win).mean())
    for t in "01":
        for a, b in ("WK", "WM"): r[a + b + t], r[a + b + t + "_lo"], r[a + b + t + "_hi"] = boot(d[a + t] - d[b + t])
    o.append(r)
r = pd.DataFrame(o); r.to_csv("results/followup/e27_summary.csv", index=False); print(r.round(4).T.to_string()); w = []
for n in ("boston", "boston2023", "philly"):
    R = []
    for f in sorted(glob.glob(f"outputs/e27/{n}__*.parquet")):
        d = pd.read_parquet(f); z = pd.read_parquet(f"outputs/e18/{n}__{d.tau.iat[0]}__30.parquet"); a = {k: A(d.y, d[k]) for k in "WKM"}; b = {k: A(z.y, z[k]) for k in "WKM"}; R.append(dict(K180=a["W"] - a["K"], K30=b["W"] - b["K"], M180=a["W"] - a["M"], M30=b["W"] - b["M"]))
    R = pd.DataFrame(R); q = dict(set=n, n=len(R), **R.mean())
    for c in "KM": q["d" + c], q["d" + c + "_lo"], q["d" + c + "_hi"] = boot(R[c + "30"] - R[c + "180"])
    w.append(q)
w = pd.DataFrame(w); w.to_csv("results/followup/e27_window.csv", index=False); print(w.round(4).T.to_string())
