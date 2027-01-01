"""E26(docs/plan_E24_26.md) → results/followup/e26_auc_loss.csv"""
import importlib.util, numpy as np, pandas as pd
from scipy.stats import norm, spearmanr
from sklearn.metrics import roc_auc_score as A
s = importlib.util.spec_from_file_location("s100", "scripts/100_e15_summary.py"); S = importlib.util.module_from_spec(s); s.loader.exec_module(S)
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))); R = []
for n, d in S.load().items():
    for k, g in d.groupby(["data", "tau"]):
        y = g.y.to_numpy() == 1; w = lg(g.W.to_numpy()); a = A(y, w); v = (w[y].var() + w[~y].var()) / 2
        for m in "KM":
            z = lg(g[m].to_numpy()) - w; rho = z.var() / v; R.append(dict(set=n, sample=m, rho=rho, auc=a, act=a - A(y, g[m]), pred=a - norm.cdf(norm.ppf(np.clip(a, .01, .99)) / np.sqrt(1 + rho)), corr=np.corrcoef(z, w)[0, 1]))
t = pd.DataFrame(R).groupby(["sample", "set"]).mean().reset_index(); t.to_csv("results/followup/e26_auc_loss.csv", index=False); print(t.round(4).to_string())
for m, g in t.groupby("sample"): print(m, "Spearman", round(spearmanr(g.act, g.pred)[0], 3), "MAE", round((g.act - g.pred).abs().mean(), 4))
