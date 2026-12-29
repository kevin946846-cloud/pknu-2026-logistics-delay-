"""DC 311 결과의 서술 통계(등록에 없던 값은 탐색으로 표시한다). 입력 outputs/e23, outputs/e40, results/tuned/e40_choice.csv → results/tuned/e41_dc_describe.csv, e41_dc_year.csv"""
import glob
import numpy as np, pandas as pd
from scipy.stats import t as T
from sklearn.metrics import roc_auc_score as A
c = pd.read_csv("results/tuned/e40_choice.csv"); c = c[c.rule == "logloss"].set_index("tau"); D = []
for f in sorted(glob.glob("outputs/e40/*.parquet")):
    g = pd.read_parquet(f); r = c.loc[str(g.tau.iat[0])]; D.append(pd.DataFrame({"tau": g.tau, "y": g.y, "e": g.e, **{a: g[f"{a}_{r[a]}"].astype(float) for a in ("W", "K", "M", "cK", "cM")}}))
d = pd.concat(D, ignore_index=True); b = d[d.e >= 90]; o = {"n_tau": d.tau.nunique(), "n": len(d), "late": d.y.mean(), "late_by_date": d.groupby("tau").y.mean().mean(), "beyond": len(b) / len(d), "n_beyond": len(b), "late_beyond": b.y.mean(), "late_share_beyond": b.y.sum() / d.y.sum()}
for a in ("W", "K", "M", "cK", "cM"):
    o["auc_" + a] = np.mean([A(g.y, g[a]) for _, g in d.groupby("tau")]); o["lvl_" + a] = d[a].sum() / d.y.sum(); o["pbey_" + a] = b[a].mean(); o["aucbey_" + a] = np.mean([A(g.y, g[a]) for _, g in b.groupby("tau") if 5 <= g.y.sum() <= len(g) - 5]); o["brier_" + a] = np.mean([((g.y - g[a]) ** 2).mean() for _, g in d.groupby("tau")])
    o["in_" + a] = np.mean([A(g.y, g[a]) for _, g in d[d.e < 90].groupby("tau")]); o["rec_" + a] = np.mean([g.y.to_numpy()[np.argsort(-g[a].to_numpy(), kind="stable")[:int(np.ceil(len(g) * .1))]].sum() / g.y.sum() for _, g in d.groupby("tau")])
t = pd.read_csv("results/tuned/e40_by_tau.csv"); s = pd.read_csv("results/followup/e23_by_tau.csv")
def tint(x, k=7): m = np.array([v.mean() for v in np.array_split(np.asarray(x, float), len(x) // k)]); h = T.ppf(.975, len(m) - 1) * m.std(ddof=1) / len(m) ** .5; return m.mean() - h, m.mean() + h
for n, x in (("t_WK", t.auc_W - t.auc_K), ("t_WM", t.auc_W - t.auc_M), ("t_cMcK", t.auc_cM - t.auc_cK), ("t1_WK", s.auc_Full - s.auc_Settled), ("t1_WM", s.auc_Full - s.auc_Past)): o[n + "_lo"], o[n + "_hi"] = tint(x)
for a in ("Full", "Settled", "Past", "cSettled", "cPast"): o["auc1_" + a] = s["auc_" + a].mean(); o["lvl1_" + a] = (s["lvl_" + a] * s.late * s.n).sum() / (s.late * s.n).sum()
o["in_WK"], o["in_WM"] = o["in_W"] - o["in_K"], o["in_W"] - o["in_M"]; o["npos_WK"] = int((t.auc_W > t.auc_K).sum()); o["n1"] = int(s.n.sum())
rng = np.random.default_rng(20261228); J = len(t); ix = (rng.integers(0, J - 6, (4000, int(np.ceil(J / 7))))[..., None] + np.arange(7)).reshape(4000, -1)[:, :J]
q = {k: np.array([A(g.y, g[k]) for _, g in d[d.e < 90].groupby("tau")]) for k in "WKM"}
for k, x in (("inWK", q["W"] - q["K"]), ("inWM", q["W"] - q["M"]), ("brWK", np.array([((g.y - g.W) ** 2).mean() - ((g.y - g.K) ** 2).mean() for _, g in d.groupby("tau")]))): v = x[ix].mean(1); o[k], o[k + "_lo"], o[k + "_hi"], o[k + "_lo90"], o[k + "_hi90"] = x.mean(), *np.quantile(v, [.025, .975, .05, .95])
pd.Series(o).to_csv("results/tuned/e41_dc_describe.csv", header=["value"]); print(pd.Series(o).round(4).to_string()); print(c[["W", "K", "M", "cK", "cM"]].apply(lambda x: x.value_counts().to_dict()).to_string())
w = t.assign(year=t.tau.str[:4], WK=t.auc_W - t.auc_K, WM=t.auc_W - t.auc_M, cMcK=t.auc_cM - t.auc_cK).groupby("year")[["late", "beyond", "pB", "pred_loss", "WK", "WM", "cMcK"]].mean(); lb = b.assign(year=b.tau.str[:4]).groupby("year").y.mean(); w["late_beyond"] = lb; w.to_csv("results/tuned/e41_dc_year.csv"); print(w.round(4).to_string())
