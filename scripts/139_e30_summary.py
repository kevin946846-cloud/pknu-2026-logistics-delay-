"""E30 요약과 사후 분해(docs/plan_E30_censored_bin.md) → results/followup/e30_summary.csv, e30_tests.csv, e30_decomp.csv, e30_counts.csv"""
import glob, importlib.util
import numpy as np, pandas as pd
from scipy.stats import norm
from sklearn.metrics import roc_auc_score as A
s = importlib.util.spec_from_file_location("s100", "scripts/100_e15_summary.py"); m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
rng = np.random.default_rng(m.SEED); R = "results/followup"; B = lambda y, p: float(np.mean((p - y) ** 2)); out, tests = [], []
for name in ("meituan", "olist2018"):
    ds = [pd.read_parquet(f) for f in sorted(glob.glob(f"outputs/e30/{name}__*.parquet"))]
    if not ds: continue
    cols = [c for c in ds[0] if c.endswith(("_full", "_frac"))]
    t = pd.DataFrame([dict(data=name, tau=str(d.tau.iat[0]), **{f"{k}|{c}": v for c in cols for k, v in (("lvl", d[c].mean() / d.y.mean()), ("brier", B(d.y, d[c])), ("auc", A(d.y, d[c])))}) for d in ds])
    for c in cols: out.append(dict(set=name, variant=c, n_tau=len(t), level=t[f"lvl|{c}"].mean(), brier=t[f"brier|{c}"].mean(), auc=t[f"auc|{c}"].mean()))
    for f in sorted({c.split("_")[0] for c in cols}):
        for q, x in (("abs level error", (t[f"lvl|{f}_frac"] - 1).abs() - (t[f"lvl|{f}_full"] - 1).abs()), ("level", t[f"lvl|{f}_frac"] - t[f"lvl|{f}_full"]), ("brier", t[f"brier|{f}_frac"] - t[f"brier|{f}_full"]), ("auc", t[f"auc|{f}_frac"] - t[f"auc|{f}_full"])):
            e, lo, hi, l9, h9, *_ = m.ci(t.assign(x=x), "x", m.BLOCK[name], rng); tests.append(dict(set=name, features=f, quantity=q + " frac-full", est=e, lo=lo, hi=hi, lo90=l9, hi90=h9))
    if name == "meituan":
        for q in ("lvl", "brier", "auc"):
            e, lo, hi, l9, h9, *_ = m.ci(t.assign(x=t[f"{q}|drop_full"] - t[f"{q}|all_full"]), "x", 3, rng); tests.append(dict(set=name, features="drop-all", quantity=q + " full", est=e, lo=lo, hi=hi, lo90=l9, hi90=h9))
    b = pd.read_csv(f"{R}/e15_by_tau.csv"); b["tau"] = b.tau.astype(str); j = t.merge(b[b["set"] == name][["tau", "brier_K", "brier_M", "brier_W"]], on="tau"); assert len(j) == len(t) and np.allclose(j.brier_W, j["brier|all_full"], atol=1e-6)
    for k in "KM":
        out.append(dict(set=name, variant={"K": "Settled", "M": "Past"}[k], n_tau=len(j), brier=j["brier_" + k].mean()))
        for v in ("all_full", "all_frac"):
            e, lo, hi, l9, h9, *_ = m.ci(j.assign(x=j[f"brier|{v}"] - j["brier_" + k]), "x", m.BLOCK[name], rng); tests.append(dict(set=name, features=v, quantity=f"brier vs {k}", est=e, lo=lo, hi=hi, lo90=l9, hi90=h9))
o, z = pd.DataFrame(out), pd.DataFrame(tests); o.to_csv(f"{R}/e30_summary.csv", index=False); z.to_csv(f"{R}/e30_tests.csv", index=False); print(o.round(4).to_string()); print(z.round(4).to_string())
D = m.load(); rows, cnt = [], []; lg = lambda p: (lambda q: np.log(q / (1 - q)))(np.clip(p.to_numpy(float), 1e-6, 1 - 1e-6)); WIN = {**m.WIN, "meituan": 120}
for name, d in D.items():
    rec = []
    for _, g in d.groupby(["data", "tau"]):
        k = int(np.ceil(len(g) * .1)); hit = {q: g.y.to_numpy()[np.argsort(-g[q].to_numpy(), kind="stable")[:k]].sum() for q in "WK"}; cnt.append(dict(set=name, n=len(g), late=g.y.sum(), k=k, W=hit["W"], K=hit["K"]))
        if WIN[name]: g = g[g.e < WIN[name]]
        if min(g.y.sum(), (1 - g.y).sum()) < 5: continue
        r = {}
        for q in "WK":
            v = lg(g[q]); a, b = v[g.y == 1], v[g.y == 0]; r[q + "D"] = a.mean() - b.mean(); r[q + "s"] = np.sqrt((a.var() + b.var()) / 2); r[q + "a"] = A(g.y, g[q]); r[q + "n"] = norm.cdf(r[q + "D"] / r[q + "s"] / np.sqrt(2))
        rec.append(r)
    r = pd.DataFrame(rec); a = r.mean()
    rows.append(dict(set=name, n_tau=len(r), auc_W=a.Wa, auc_K=a.Ka, norm_W=a.Wn, norm_K=a.Kn, err_W=(r.Wa - r.Wn).abs().mean(), err_K=(r.Ka - r.Kn).abs().mean(), share_mean=np.log(a.KD / a.WD), share_spread=-np.log(a.Ks / a.Ws)))
q = pd.DataFrame(rows); q["usable"] = q[["err_W", "err_K"]].max(axis=1) <= .02; q.to_csv(f"{R}/e30_decomp.csv", index=False); print(q.round(4).to_string())
c = pd.DataFrame(cnt); c["extra"] = c.W - c.K; c = c.groupby("set").mean(); c.to_csv(f"{R}/e30_counts.csv"); print(c.round(1).to_string())
