"""E17a 요약(docs/plan_E17_theory_check.md 예측 A~D). 출력: results/followup/e17_summary.csv"""
import pandas as pd
from scipy.stats import spearmanr
pd.set_option("display.width", 220)
d = pd.read_csv("results/followup/e17_theory_check.csv")
g = d.groupby(["drift", "rho", "n", "sample"])[["late", "pred", "pcoc", "auc", "auc_oracle", "n_used"]].mean()
g["theory"] = d.groupby(["drift", "rho", "n", "sample"]).theory.max()
g = g.reset_index()
g.to_csv("results/followup/e17_summary.csv", index=False)
a = g[(g.drift == 0) & (g.n == 32000)].copy()
a["rel"] = a.pred / a.theory - 1
print("A\n", a[["rho", "sample", "theory", "pred", "rel", "pcoc", "auc", "auc_oracle"]].round(3).to_string(), "\nwithin 10%:", (a.rel.abs() < .1).sum(), "/", len(a))
u = g.pivot_table(index=["drift", "rho", "n"], columns="sample", values=["auc", "pcoc", "late", "pred"])
w = pd.DataFrame({"W-M": u.auc.W - u.auc.M, "W-K": u.auc.W - u.auc.K, "M-K": u.auc.M - u.auc.K, "K-D": u.auc.K - u.auc.D})
s = d.pivot_table(index=["drift", "rho", "n", "seed"], columns="sample", values="auc")
w["W-M se"] = (s.W - s.M).groupby(level=[0, 1, 2]).sem()
print(w.round(4).to_string())
x = w.loc[0.0].reset_index(); x["neff"] = x.n * (1 - x.rho)
print("B spearman", spearmanr(x["W-M"], x.neff))
p = u.pcoc.loc[0.3]
print("C/D\n", p.round(3).to_string(), "\nM<W:", (p.M < p.W).sum(), " K<M<W<1:", ((p.K < p.M) & (p.M < p.W) & (p.W < 1)).sum(), "/", len(p))
