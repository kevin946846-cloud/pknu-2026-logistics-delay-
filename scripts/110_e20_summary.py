"""E20 요약 → results/followup/e20_summary.csv"""
import numpy as np, pandas as pd
rng = np.random.default_rng(20261226)
def boot(x, b=3, B=4000):
    x = np.asarray(x, float); n = len(x); k = int(np.ceil(n / b)); s = rng.integers(0, n - b + 1, (B, k))
    v = x[(s[..., None] + np.arange(b)).reshape(B, -1)[:, :n]].mean(1); return x.mean(), *np.quantile(v, [.025, .975])
by = pd.read_csv("results/followup/e15_by_tau.csv"); out = []
for n in ("boston", "boston2023", "philly", "meituan", "olist2018", "olist2017", "lade"):
    d = pd.read_csv(f"results/followup/e20_{n}.csv"); b = by[by.set == n].copy()
    b["key"] = b.tau.astype(str) if n != "lade" else b.data.str.replace("lade_", "") + "|" + b.tau.astype(str)
    d = d[d.tau.isin(b.key)]; m = d.merge(b, left_on="tau", right_on="key", suffixes=("", "_0")).sort_values("tau"); assert len(m) == len(d), (n, len(m), len(d))
    o = dict(set=n, n_tau=len(m), **{k: m["auc_" + k].mean() for k in ("W", "Ws", "M", "K", "Kw", "Kz") if "auc_" + k in m}, **{"lvl_" + k: m["lvl_" + k].mean() for k in ("Ws", "Kw", "Kz") if "lvl_" + k in m}, lvl_K=m.pcoc_K.mean(), lvl_M=m.pcoc_M.mean())
    for nm, x in (("WWs", m.auc_W - m.auc_Ws), ("WsM", m.auc_Ws - m.auc_M), ("KwK", m.auc_Kw - m.auc_K), ("WKw", m.auc_W - m.auc_Kw), ("KKz", m.auc_K - m.auc_Kz if "auc_Kz" in m else None)):
        if x is not None: o[nm], o[nm + "_lo"], o[nm + "_hi"] = boot(x)
    out.append(o)
r = pd.DataFrame(out); r.to_csv("results/followup/e20_summary.csv", index=False); print(r.round(4).T.to_string())
