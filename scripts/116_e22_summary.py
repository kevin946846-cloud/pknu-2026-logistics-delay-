"""E22 요약 → results/followup/e22_summary.csv"""
import numpy as np, pandas as pd
rng = np.random.default_rng(20261226)
def boot(x, b=3, B=4000):
    x = np.asarray(x, float); n = len(x); k = int(np.ceil(n / b)); s = rng.integers(0, n - b + 1, (B, k)); v = x[(s[..., None] + np.arange(b)).reshape(B, -1)[:, :n]].mean(1); return x.mean(), *np.quantile(v, [.025, .975])
by = pd.read_csv("results/followup/e15_by_tau.csv"); by = by[by.set == "lade"]; by["data"] = by.data.str.replace("lade_", ""); by["tau"] = by.tau.astype(str); o = []
for t in ("hour", "dow", "load2h", ""):
    d = pd.read_csv(f"results/followup/e19_lade{'_' + t if t else ''}.csv").merge(by, on=["data", "tau"], suffixes=("", "_0")).sort_values(["data", "tau"])
    r = dict(removed=t or "all three", n=len(d), ratio=(d.mean_K / d.mean_M).mean(), ratio0=(d.pcoc_K / d.pcoc_M).mean(), W=d.auc_W.mean(), M=d.auc_M.mean(), K=d.auc_K.mean())
    r["dr"], r["dr_lo"], r["dr_hi"] = boot(d.mean_K / d.mean_M - d.pcoc_K / d.pcoc_M); r["dWK"], r["dWK_lo"], r["dWK_hi"] = boot((d.auc_W - d.auc_K) - (d.auc_W_0 - d.auc_K_0)); o.append(r)
r = pd.DataFrame(o); r.to_csv("results/followup/e22_summary.csv", index=False); print(r.round(3).to_string())
