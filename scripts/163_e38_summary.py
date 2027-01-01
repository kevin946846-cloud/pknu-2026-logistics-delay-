"""E38 요약(docs/plan_E38_review3.md) → results/tuned/e38_*.csv. 저장소 최상위에서 실행한다."""
import importlib.util, os
import numpy as np, pandas as pd
from scipy.stats import spearmanr, t as tdist
s = importlib.util.spec_from_file_location("s100", "scripts/100_e15_summary.py"); S = importlib.util.module_from_spec(s); s.loader.exec_module(S); S.BLOCK["philly"] = 7
R, X = "results/tuned/", "fixed/results/followup/"; pd.set_option("display.width", 230); pd.set_option("display.max_columns", 40)
def boot(x, b=3, B=4000, seed=S.SEED):
    rng = np.random.default_rng(seed); x = np.asarray(x, float); n = len(x); k = int(np.ceil(n / b)); st = rng.integers(0, n - b + 1, (B, k)); v = x[(st[..., None] + np.arange(b)).reshape(B, -1)[:, :n]].mean(1); return x.mean(), *np.quantile(v, [.025, .975])
key = lambda d: d.data.astype(str).str.replace("lade_", "") + "|" + d.tau.astype(str).str[:19]
# 1. 연도별 손실
t = pd.read_csv("results/tuned/main/e15_by_tau.csv"); l = pd.read_csv(R + "e37_loss_by_tau.csv"); l = l.merge(t[["set", "data", "tau", "n", "auc_W", "auc_M"]], on=["set", "data", "tau"]); q = l[l.set.isin(["boston", "boston2023", "philly"])].copy(); q["year"] = q.tau.str[:4]; q["WM"] = q.auc_W - q.auc_M
y = q.groupby(["set", "year"], sort=False).agg(n_tau=("obs", "size"), pB=("pB_1", "mean"), nB=("nB_1", "mean"), pred=("loss_1", "mean"), WK=("obs", "mean"), WM=("WM", "mean")).reset_index(); y.to_csv(R + "e38_year.csv", index=False); print(y.round(3).to_string()); print("연도 13칸 순위상관", spearmanr(y.pred, y.WK)[0], "평균 절대 오차", (y.pred - y.WK).abs().mean())
rows = []
for n, bs in (("boston", (3, 12)), ("boston2023", (3, 11)), ("philly", (7, 26))):
    g = q[q.set == n].sort_values("tau")
    for b in bs:
        for c in ("obs", "WM"): m, lo, hi = boot(g[c], b); rows.append(dict(set=n, block=b, contrast=c, mean=m, lo=lo, hi=hi, rho=spearmanr(g.loss_1, g.obs)[0]))
pd.DataFrame(rows).to_csv(R + "e38_blocks.csv", index=False); print(pd.DataFrame(rows).round(3).to_string())
# 2. 담당 피처를 뺀 전체 시점
fx = pd.read_csv(X + "e15_by_tau.csv"); fx["k"] = key(fx); out = []
for n, b in (("boston", 3), ("boston2023", 3), ("philly", 7)):
    p = X + f"e38_routing_all_{n}.csv"
    if not os.path.exists(p): continue
    d = pd.read_csv(p); d["k"] = key(d); m = d.merge(fx[fx.set == n], on="k", suffixes=("", "_0")).sort_values("k"); o = dict(set=n, n_tau=len(m), W0=m.auc_W.mean(), W1=m.auc_W_d.mean(), M1=m.auc_M_d.mean(), K1=m.auc_K_d.mean())
    for k, x in (("WK0", m.auc_W - m.auc_K), ("WK1", m.auc_W_d - m.auc_K_d), ("WM0", m.auc_W - m.auc_M), ("WM1", m.auc_W_d - m.auc_M_d)): o[k], o[k + "_lo"], o[k + "_hi"] = boot(x, b)
    out.append(o)
if out: pd.DataFrame(out).to_csv(R + "e38_routing_all.csv", index=False); print(pd.DataFrame(out).round(3).T.to_string())
# 3. 원인을 모르던 손실
out = []
for n in ("olist2017", "lade"):
    p = X + f"e38_unexplained_{n}.csv"
    if not os.path.exists(p): continue
    d = pd.read_csv(p); u = X + f"e38_unexplained_{n}_in.csv"
    if os.path.exists(u): v = pd.read_csv(u); assert list(v.tau) == list(d.tau) and np.allclose(v.all_K, d.all_K); d = d.join(v[[c for c in v if c.startswith(("in_", "simin_"))]])
    d["set"] = n; f0 = fx[fx.set == n].set_index("k"); o = dict(set=n, n_tau=len(d), arrival=d.arrival.mean(), arrival0=d.get("arrival0", pd.Series(dtype=float)).mean()); g = d.sort_values(["data", "tau"])
    def add(k, x): o[k], o[k + "_lo"], o[k + "_hi"], *_ = S.ci(g.assign(x=x), "x", S.BLOCK[n] if n == "olist2017" else 2, np.random.default_rng(S.SEED))
    for tg in ("all", "drop1", "drop3"): add(tg, g[f"{tg}_W"] - g[f"{tg}_K"]); o[tg + "_W"] = g[tg + "_W"].mean(); o[tg + "_K"] = g[tg + "_K"].mean(); add(tg + "_WM", g[f"{tg}_W"] - g[f"{tg}_M"])
    if "in_all_W" in g: add("in_all", g.in_all_W - g.in_all_K); add("in_sim", g.simin_all_W - g.simin_all_K)
    add("chg1", (g.drop1_W - g.drop1_K) - (g.all_W - g.all_K)); add("chg3", (g.drop3_W - g.drop3_K) - (g.all_W - g.all_K)); add("sim", g.sim_all_W - g.sim_all_K); o["simlvl_K"] = g.simlvl_all_K.mean(); o["simlvl_W"] = g.simlvl_all_W.mean(); o["top"] = "; ".join(f"{a}:{c}" for a, c in d.top.str.split("|").str[0].value_counts().head(4).items()); o["top3"] = "; ".join(f"{a}:{c}" for a, c in d.top.str.split("|").explode().value_counts().head(6).items()); out.append(o)
if out: pd.DataFrame(out).to_csv(R + "e38_unexplained.csv", index=False); print(pd.DataFrame(out).round(4).T.to_string())
