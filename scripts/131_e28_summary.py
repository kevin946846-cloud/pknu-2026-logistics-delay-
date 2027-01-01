"""E28 요약 → results/followup/e28_seeds.csv, e28_sensitivity.csv"""
import importlib.util, numpy as np, pandas as pd
s = importlib.util.spec_from_file_location("s100", "scripts/100_e15_summary.py"); S = importlib.util.module_from_spec(s); s.loader.exec_module(S)
rng = np.random.default_rng(20261226); by = pd.read_csv("results/followup/e15_by_tau.csv"); by["tau"] = by.tau.astype(str); out, sen = [], []
def ix(n, b, B=4000): k = int(np.ceil(n / b)); return (rng.integers(0, n - b + 1, (B, k))[..., None] + np.arange(b)).reshape(B, -1)[:, :n]
for n in ("boston", "boston2023", "meituan", "olist2018", "olist2017", "lade"):
    d = pd.read_csv(f"results/followup/e28_{n}.csv"); b = by[by.set == n].copy(); b["key"] = b.tau if n != "lade" else b.data.str.replace("lade_", "") + "|" + b.tau
    m = d.merge(b, left_on="tau", right_on="key", suffixes=("", "_0")).sort_values("tau"); N = len(m); ns = sum(c[0] == "W" and c[1:].isdigit() for c in d); P = {k: np.c_[m["auc_" + k], m[[f"{k}{i}" for i in range(1, ns + 1)]]] for k in "WKM"}
    I = ix(N, 3); o = dict(set=n, n=N, seeds=ns + 1); 
    def bs(a, b_): return (a[I[:, :, None], rng.integers(0, ns + 1, (4000, 1, ns + 1))] - b_[I[:, :, None], rng.integers(0, ns + 1, (4000, 1, ns + 1))]).mean((1, 2))
    for a, c in (("W", "K"), ("W", "M")):
        v = bs(P[a], P[c]); o[a + c] = (P[a] - P[c]).mean(); o[a + c + "_lo"], o[a + c + "_hi"], o[a + c + "_lo90"], o[a + c + "_hi90"] = np.quantile(v, [.025, .975, .05, .95]); o[a + c + "_sdseed"] = (P[a] - P[c]).mean(0).std(ddof=1)
    for f in ("0.02", "0.005", "0.1"): x = (m["Kc" + f] - m.auc_K).to_numpy(); q = x[I].mean(1); o["c" + f], o["c" + f + "_lo"], o["c" + f + "_hi"] = x.mean(), *np.quantile(q, [.025, .975]); o["lvl" + f] = m["lvl" + f].mean()
    o["lvlK"] = m.pcoc_K.mean(); o["lvlM"] = m.pcoc_M.mean(); out.append(o)
for n, g in by.groupby("set"):
    for b in sorted({1, S.BLOCK[n], 2 * S.BLOCK[n]}):
        r = dict(set=n, block=b)
        for k, x in (("WK", g.auc_W - g.auc_K), ("WM", g.auc_W - g.auc_M)): r[k], r[k + "_lo"], r[k + "_hi"], r[k + "_lo90"], r[k + "_hi90"], *_ = S.ci(g.assign(x=x), "x", b, rng)
        for z in (.005, .01, .02): r[f"eq{z}"] = r["WM_lo90"] > -z and r["WM_hi90"] < z
        sen.append(r)
r = pd.DataFrame(out); r.to_csv("results/followup/e28_seeds.csv", index=False); print(r.round(4).T.to_string()); t = pd.DataFrame(sen); t.to_csv("results/followup/e28_sensitivity.csv", index=False); print(t.round(4).to_string())
