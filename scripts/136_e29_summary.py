"""E29·E29b 요약(docs/plan_E29_bin_cap.md) → results/followup/e29_summary.csv, e29_window.csv, e29_exclusion.csv, e29_beyond.csv"""
import glob, importlib.util
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score as A
s = importlib.util.spec_from_file_location("s100", "scripts/100_e15_summary.py"); m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
rng = np.random.default_rng(m.SEED); R = "results/followup"; base = pd.read_csv(f"{R}/e15_by_tau.csv"); base["tau"] = base.tau.astype(str)
read = lambda pat: [pd.read_parquet(f) for f in sorted(glob.glob(pat))]


def by_tau(ds):
    return pd.DataFrame([dict(data=d.data.iat[0], tau=str(d.tau.iat[0]), n=len(d), late=d.y.mean(), **{"auc_" + k: A(d.y, d[k]) for k in "WKMD" if k in d}, **{"pcoc_" + k: d[k].mean() / d.y.mean() for k in "WKMD" if k in d}) for d in ds])


def verdict(l90, h90, lo, hi):
    return "equivalent" if l90 > -.01 and h90 < .01 else "different" if lo > 0 or hi < 0 else "inconclusive"


def contrast(t, name, o):
    for a, b in (("W", "K"), ("W", "M")):
        est, lo, hi, l90, h90, *_ = m.ci(t.assign(x=t["auc_" + a] - t["auc_" + b]), "x", m.BLOCK[name], rng); o.update({a + b: est, a + b + "_lo": lo, a + b + "_hi": hi, a + b + "_lo90": l90, a + b + "_hi90": h90})
    o["WM_verdict"] = verdict(o["WM_lo90"], o["WM_hi90"], o["WM_lo"], o["WM_hi"]); return o


rows, bey = [], []
for name in ("boston", "boston2023", "olist2018", "lade"):
    ds = read(f"outputs/e29/{name}__*.parquet")
    if not ds: continue
    t = by_tau(ds); b = base[base["set"] == name].merge(t[["data", "tau"]], on=["data", "tau"]); assert len(b) == len(t), (name, len(b), len(t))
    for lab, z in (("cap", b), ("full", t)):
        rows.append(contrast(z, name, dict(set=name, bins=lab, n_tau=len(z), **{c: z[c].mean() for c in z if c[:4] in ("auc_", "pcoc") and c[-2] == "_"})))
    if name != "olist2018":
        d = pd.concat(ds); L = 24 if name == "lade" else 90; g = d[d.e >= L]; bey.append(dict(set=name, n=len(g), late=g.y.mean(), **{k: g[k].mean() for k in "WKMD"}, **{"auc_" + k: np.mean([A(q.y, q[k]) for _, q in g.groupby(["data", "tau"]) if min(q.y.sum(), (1 - q.y).sum()) >= 5]) for k in "WM"}))
r = pd.DataFrame(rows); r.to_csv(f"{R}/e29_summary.csv", index=False); pd.DataFrame(bey).to_csv(f"{R}/e29_beyond.csv", index=False)
print(r.round(4).T.to_string()); print(pd.DataFrame(bey).round(4).to_string())
win = []
for name in ("boston", "boston2023"):
    ds = read(f"outputs/e29/w180_{name}__*.parquet")
    if not ds: continue
    t = by_tau(ds); q = by_tau([d.assign(data=name) for d in read(f"outputs/e18/{name}__*__30.parquet")]); f90 = by_tau(read(f"outputs/e29/{name}__*.parquet"))
    z = t.merge(q, on="tau", suffixes=("", "_30")).merge(f90, on="tau", suffixes=("", "_90")).sort_values("tau"); assert len(z) == len(t)
    o = dict(set=name, n_tau=len(z), **{f"auc_{k}": z["auc_" + k].mean() for k in "WKM"}, **{f"auc_{k}_90": z[f"auc_{k}_90"].mean() for k in "WKM"})
    z["data"] = name
    for nm, x in (("WK180", z.auc_W - z.auc_K), ("WM180", z.auc_W - z.auc_M), ("dWK", (z.auc_W_30 - z.auc_K_30) - (z.auc_W - z.auc_K)), ("dWM", (z.auc_W_30 - z.auc_M_30) - (z.auc_W - z.auc_M)), ("dW", z.auc_W - z.auc_W_90), ("dK", z.auc_K - z.auc_K_90), ("dM", z.auc_M - z.auc_M_90)):
        o[nm], o[nm + "_lo"], o[nm + "_hi"], *_ = m.ci(z.assign(x=x), "x", 3, rng)
    win.append(o)
if win: w = pd.DataFrame(win); w.to_csv(f"{R}/e29_window.csv", index=False); print(w.round(4).T.to_string())
ex = []
for name in ("olist2018", "lade"):
    ds = read(f"outputs/e29b/{name}__*.parquet")
    if not ds: continue
    t = by_tau(ds); b = base[base["set"] == name]; c = [x for x in t if x in b]
    z = pd.concat([b[c], t[c]]).sort_values(["data", "tau"]); ex.append(contrast(z, name, dict(set=name, n_main=len(b), n_added=len(t), n_tau=len(z))))
if ex: x = pd.DataFrame(ex); x.to_csv(f"{R}/e29_exclusion.csv", index=False); print(x.round(4).T.to_string())
