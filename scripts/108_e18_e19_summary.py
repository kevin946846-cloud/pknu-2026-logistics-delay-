"""E18(창 길이), E19(대리 피처 제거) 요약 → results/followup/e18_summary.csv, e18_tests.csv, e19_summary.csv"""
import glob, importlib.util, sys
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score as A
rng = np.random.default_rng(20261226)
def boot(x, b=3, B=4000):
    x = np.asarray(x, float); n = len(x); k = int(np.ceil(n / b)); s = rng.integers(0, max(n - b, 0) + 1, (B, k))
    v = x[(s[..., None] + np.arange(b)).reshape(B, -1)[:, :n] % n].mean(1); return x.mean(), *np.quantile(v, [.025, .975, .05, .95])
rows, tests, chk = [], [], []
for n in ("boston", "boston2023", "philly"):
    R = []
    for f in sorted(glob.glob(f"outputs/e18/{n}__*.parquet")):
        d = pd.read_parquet(f); R.append((d.tau.iat[0], int(d.L.iat[0]), d))
    if not R: continue
    taus = sorted({t for t, l, _ in R if {30, 180} <= {b for a, b, _ in R if a == t}})
    D = {(t, l): d for t, l, d in R}
    s = importlib.util.spec_from_file_location("s100", "scripts/100_e15_summary.py"); S = importlib.util.module_from_spec(s); s.loader.exec_module(S)
    E = S.load()[n]; E["day"] = pd.to_datetime(E.tau).dt.date.astype(str)
    for t in taus:
        g = E[E.day == t]
        if (t, 90) in D and len(g) == len(D[t, 90]): chk.append(np.abs(g.M.to_numpy() - D[t, 90].M.to_numpy()).max())
        if len(g): D[t, 90] = g
    rec = []
    for t in taus:
        for l in (30, 90, 180):
            d = D[t, l]; b = d.e >= l
            rec.append(dict(tau=t, L=l, beyond=b.mean(), nb=b.sum(), lateb=d.y[b].mean() if b.any() else np.nan, Kb=d.K[b].mean() if b.any() else np.nan, **{"auc_" + k: A(d.y, d[k]) for k in "WKM"}, **{"lvl_" + k: d[k].mean() / d.y.mean() for k in "WKM"}))
    r = pd.DataFrame(rec); r["WM"] = r.auc_W - r.auc_M; r["WK"] = r.auc_W - r.auc_K
    for l, g in r.groupby("L"):
        o = dict(set=n, L=l, n_tau=len(g), beyond=g.beyond.mean(), late_beyond=np.average(g.lateb.fillna(0), weights=g.nb), K_beyond=np.average(g.Kb.fillna(0), weights=g.nb), **g[[c for c in g if c[:4] in ("auc_", "lvl_")]].mean())
        for c in ("WM", "WK"): o[c], o[c + "_lo"], o[c + "_hi"], o[c + "_lo90"], o[c + "_hi90"] = boot(g[c])
        rows.append(o)
    p = r.pivot(index="tau", columns="L")
    for c in ("WM", "WK"):
        v = boot((p[c][30] - p[c][180]).to_numpy()); tests.append(dict(set=n, test=f"{c}: L30 - L180", n_tau=len(p), est=v[0], lo=v[1], hi=v[2]))
    for k in "WMK":
        v = boot((p["auc_" + k][180] - p["auc_" + k][90]).to_numpy()); tests.append(dict(set=n, test=f"AUC {k}: L180 - L90", n_tau=len(p), est=v[0], lo=v[1], hi=v[2]))
pd.set_option("display.width", 250, "display.max_columns", 50)
if rows:
    r = pd.DataFrame(rows); r.to_csv("results/followup/e18_summary.csv", index=False); print(r.round(4).T.to_string()); t = pd.DataFrame(tests); t.to_csv("results/followup/e18_tests.csv", index=False); print(t.round(4).to_string()); print("L=90 refit check", chk)
by = pd.read_csv("results/followup/e15_by_tau.csv"); by["tau"] = by.tau.astype(str); out = []
for n in ("lade", "meituan"):
    try: d = pd.read_csv(f"results/followup/e19_{n}.csv")
    except FileNotFoundError: continue
    b = by[by.set == n].copy()
    if n == "lade": b["data"] = b.data.str.replace("lade_", "")
    m = d.merge(b, on=["data", "tau"], suffixes=("", "_0")); m = m.sort_values(["data", "tau"])
    m["r1"] = m.mean_K / m.mean_M; m["r0"] = m.pcoc_K / m.pcoc_M; m["g1"] = m.auc_W - m.auc_K; m["g0"] = m.auc_W_0 - m.auc_K_0
    o = dict(set=n, n_tau=len(m), of=len(d), ratio_before=m.r0.mean(), ratio_after=m.r1.mean(), WK_before=m.g0.mean(), WK_after=m.g1.mean(), **{k + a: m[k + b_].mean() for k in ("auc_W", "auc_M", "auc_K") for a, b_ in (("_before", "_0"), ("_after", ""))})
    for nm, x in (("d_ratio", m.r1 - m.r0), ("d_WK", m.g1 - m.g0)): o[nm], o[nm + "_lo"], o[nm + "_hi"], *_ = boot(x)
    out.append(o)
if out: x = pd.DataFrame(out); x.to_csv("results/followup/e19_summary.csv", index=False); print(x.round(4).T.to_string())
