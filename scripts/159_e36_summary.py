"""E36 요약(docs/plan_E36_review2.md) → results/tuned/e36_*.csv. 저장소 최상위에서 실행한다."""
import glob, importlib.util, os
import numpy as np, pandas as pd
s = importlib.util.spec_from_file_location("s100", "scripts/100_e15_summary.py"); S = importlib.util.module_from_spec(s); s.loader.exec_module(S); S.BLOCK["philly"] = 7
R, X, Tn = "results/tuned/", "fixed/results/followup/", "tuned/results/followup/"; rng = np.random.default_rng(S.SEED); pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40)
key = lambda d: d.data.astype(str).str.replace("lade_", "") + "|" + d.tau.astype(str).str[:19]
def add(o, k, g, x, b): o[k], o[k + "_lo"], o[k + "_hi"], *_ = S.ci(g.assign(x=np.asarray(x)), "x", b, rng)
def boot(x, b=3, B=4000):
    x = np.asarray(x, float); n = len(x); k = int(np.ceil(n / b)); st = rng.integers(0, n - b + 1, (B, k)); v = x[(st[..., None] + np.arange(b)).reshape(B, -1)[:, :n]].mean(1); return x.mean(), *np.quantile(v, [.025, .975])
t = pd.read_csv(Tn + "e15_by_tau.csv"); t["k"] = key(t); t["Y"] = t.n * t.late
c = pd.concat([pd.read_csv(f) for f in glob.glob("tuned/outputs/e15c/*.csv")]); c["k"] = key(c); j = t.merge(c[["set", "k", "auc_cK", "auc_cM", "pcoc_cK", "pcoc_cM"]], on=["set", "k"]); assert len(j) == len(t)
# 표본 x 모형, 합산 수준비
ch = pd.concat([pd.read_csv(R + f) for f in ("e33_choice.csv", "e33_choice_philly.csv")]); ch["k"] = key(ch); q = ch.merge(t[["set", "k", "n", "late", "Y"]], on=["set", "k"]); rows, lv = [], []
for n, g in j.groupby("set", sort=False):
    o = dict(set=n, cK=g.auc_cK.mean(), cM=g.auc_cM.mean())
    for k, a, b in (("WcK", "auc_W", "auc_cK"), ("WcM", "auc_W", "auc_cM"), ("cMcK", "auc_cM", "auc_cK"), ("McM", "auc_M", "auc_cM"), ("KcK", "auc_K", "auc_cK"), ("WK", "auc_W", "auc_K"), ("WM", "auc_W", "auc_M")): add(o, k, g, g[a] - g[b], S.BLOCK[n])
    rows.append(o); o = dict(set=n, **{"lvl_" + a: (g["pcoc_" + a] * g.Y).sum() / g.Y.sum() for a in ("W", "M", "K", "D", "cK", "cM")}, **{f"q{int(100*p)}_W": g.pcoc_W.quantile(p) for p in (.1, .9)}); u = q[q.set == n]
    for i in range(6):
        for a in "WMK": o[f"lvl_{a}_{i}"] = (u[f"lvl_{a}_{i}"] * u.Y).sum() / u.Y.sum()
    lv.append(o)
pd.DataFrame(rows).to_csv(R + "e36_sample_model.csv", index=False); pd.DataFrame(lv).to_csv(R + "e36_levels.csv", index=False); print(pd.DataFrame(rows).round(3).T.to_string()); print(pd.DataFrame(lv).iloc[:, :9].round(2).to_string())
# AUC 기준 선택에서의 포착률
if glob.glob("outputs/e33/*.parquet"):
    top = lambda y, p: y[np.argsort(-p, kind="stable")[:max(1, int(np.ceil(len(y) * .1)))]].sum() / y.sum(); z = []
    F = {}
    for f in glob.glob("outputs/e33/*.parquet"): h = pd.read_parquet(f, columns=["data", "tau"]).iloc[0]; F[(os.path.basename(f).split("__")[0], str(h.data).replace("lade_", "") + "|" + str(h.tau)[:19])] = f
    for _, r in q.iterrows():
        g = pd.read_parquet(F[(r.set, r.k)], columns=["y", f"W_{int(r.a_W)}", f"K_{int(r.a_K)}"]); y = g.y.to_numpy(); z.append(dict(set=r.set, data=r.data, tau=r.tau, x=top(y, g.iloc[:, 1].to_numpy()) - top(y, g.iloc[:, 2].to_numpy())))
    z = pd.DataFrame(z); out = []
    for n, g in z.groupby("set", sort=False): o = dict(set=n); add(o, "WK", g, g.x, S.BLOCK[n]); out.append(o)
    pd.DataFrame(out).to_csv(R + "e36_capture_auc.csv", index=False); print(pd.DataFrame(out).round(4))
# 담당 피처 제거
out = []; fx = pd.read_csv(X + "e15_by_tau.csv"); fx["k"] = key(fx)
for n in ("boston", "boston2023", "philly"):
    p = X + f"e36_routing_{n}.csv"
    if not os.path.exists(p): continue
    d = pd.read_csv(p); d["k"] = key(d); m = d.merge(fx[fx.set == n], on="k", suffixes=("", "_0")).sort_values("k"); o = dict(set=n, n_tau=len(m), W0=m.auc_W.mean(), W1=m.auc_W_d.mean())
    for k, x in (("WK0", m.auc_W - m.auc_K), ("WK1", m.auc_W_d - m.auc_K_d), ("WM0", m.auc_W - m.auc_M), ("WM1", m.auc_W_d - m.auc_M_d)): o[k], o[k + "_lo"], o[k + "_hi"] = boot(x)
    out.append(o)
pd.DataFrame(out).to_csv(R + "e36_routing.csv", index=False); print(pd.DataFrame(out).round(4).T.to_string())
# LaDe 2x2
out = []
for f in sorted(glob.glob(X + "e36_lade_*.csv")):
    d = pd.read_csv(f).assign(set="lade"); o = dict(cap=d.cap.iat[0], how=d.how.iat[0], n=len(d), auc_W=d.auc_W.mean(), auc_M=d.auc_M.mean(), lvl_W=(d.mean_W * d.n).sum() / (d.late * d.n).sum(), lvl_M=(d.mean_M * d.n).sum() / (d.late * d.n).sum()); add(o, "WM", d, d.auc_W - d.auc_M, 2); out.append(o)
pd.DataFrame(out).to_csv(R + "e36_lade_2x2.csv", index=False); print(pd.DataFrame(out).round(4).to_string())
