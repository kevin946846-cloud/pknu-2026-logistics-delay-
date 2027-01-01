"""E52 요약(docs/plan_E50_split_window.md): LaDe의 네 표본 위험 모형을 24시간과 72시간 창으로 비교한다.
사용: PYTHONPATH=. python scripts/191_lade72_summary.py → results/tuned/e52_summary.csv, e52_diff.csv, e52_by_tau.csv"""
import glob
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

src = Path("scripts/186_split_hybrid_capacity.py").read_text()
ns = {"__name__": "x"}
exec(compile(src[:src.index("SM, DF, BT, REL = ")], "186", "exec"), ns)
boot, rec, off, sg, lg, HOR, R = (ns[k] for k in ("boot", "rec", "off", "sg", "lg", "HOR", "R"))

frames = []
for f in sorted(glob.glob("outputs/e52/lade__*.parquet")):
    a, b, c = pd.read_parquet(f), pd.read_parquet("outputs/e33/" + Path(f).name), pd.read_parquet("outputs/e51/" + Path(f).name)
    assert (a.y.to_numpy() == b.y.to_numpy()).all() and (a.y.to_numpy() == c.y.to_numpy()).all()
    g = a[["data", "tau", "y", "e"]].copy()
    for i in range(6):
        for s in "WKMD":
            g[f"{s}72_{i}"], g[f"{s}24_{i}"] = a[f"{s}_{i}"].to_numpy(), b[f"{s}_{i}"].to_numpy()
        for s in ("cK", "cM"):
            g[f"{s}72_{i}"], g[f"{s}24_{i}"] = c[f"{s}72_{i}"].to_numpy(), b[f"{s}_{i}"].to_numpy()
    frames.append(g)

METHODS = [s + w for w in ("24", "72") for s in ("W", "K", "M", "D", "cK", "cM")]
rows = []
for city in dict.fromkeys(g.data.iat[0] for g in frames):
    C = sorted([g for g in frames if g.data.iat[0] == city], key=lambda g: pd.Timestamp(g.tau.iat[0]))
    for j, g in enumerate(C):
        tau, y, e = pd.Timestamp(g.tau.iat[0]), g.y.to_numpy(float), g.e.to_numpy(float)
        past = [h[(pd.Timestamp(h.tau.iat[0]) + pd.to_timedelta(HOR["lade"] + h.e.to_numpy(float), unit="h")) <= tau] for h in C[:j]]
        past = pd.concat(past) if past else g.iloc[:0]
        py, pe = past.y.to_numpy(float), past.e.to_numpy(float)
        enough = len(py) >= 200 and py.sum() >= 10
        r = {"data": city, "tau": str(tau), "n": len(y), "late": y.sum()}
        for m in METHODS:
            pick = 3
            if enough:
                p = np.clip(past[[f"{m}_{i}" for i in range(6)]].to_numpy(float), 1e-6, 1 - 1e-6)
                pick = int(np.argmin(-(py[:, None] * np.log(p) + (1 - py[:, None]) * np.log1p(-p)).mean(0)))
            v = g[f"{m}_{pick}"].to_numpy(float)
            r.update({"auc_" + m: roc_auc_score(y, v), "q10_" + m: rec(y, v, .1), "sum_" + m: v.sum()})
            long_ = e >= float(m[-2:])
            if (~long_ & (y == 1)).sum() >= 5:
                r["in_" + m] = roc_auc_score(y[~long_], v[~long_])
            r["share_" + m[-2:]] = long_.mean()
            if m.startswith("cM"):
                edges = np.quantile(pe, [1 / 3, 2 / 3]) if len(pe) else np.array([24.])
                now, was, z = np.searchsorted(edges, e, "right"), np.searchsorted(edges, pe, "right"), lg(v)
                for b in range(len(edges) + 1):
                    s = was == b
                    if s.sum() >= 200 and min(py[s].sum(), (1 - py[s]).sum()) >= 10:
                        z[now == b] += off(lg(past[f"{m}_{pick}"].to_numpy(float)[s]), py[s])
                r.update({f"auc_{m}o": roc_auc_score(y, z), f"q10_{m}o": rec(y, z, .1), f"sum_{m}o": sg(z).sum()})
        rows.append(r)
t = pd.DataFrame(rows)
t.to_csv(R + "e52_by_tau.csv", index=False)
strata = t.data.to_numpy()
names = [c[4:] for c in t if c.startswith("auc_")]
s = pd.DataFrame([{"method": m, "n": len(t), "auc": t["auc_" + m].mean(), "level": t["sum_" + m].sum() / t.late.sum(), "q10": t["q10_" + m].mean(), "auc_in": t["in_" + m].mean() if "in_" + m in t else np.nan} for m in names])
s.to_csv(R + "e52_summary.csv", index=False)
out = []
for w in ("24", "72"):
    for a, b in (("W", "K"), ("M", "K"), ("W", "M"), ("W", "cK"), ("W", "cMo"), ("cM", "cK")):
        A, Bn = a + w, (b[:-1] + w + "o") if b.endswith("o") else b + w
        for kind in ("auc_", "in_", "q10_"):
            if kind + A in t and kind + Bn in t:
                x = (t[kind + A] - t[kind + Bn]).dropna()
                est, lo, hi, lo90, hi90 = boot(x, strata[x.index], 2)
                out.append(dict(window=w, pair=f"{a} - {b}", item=kind[:-1], n=len(x), est=est, lo=lo, hi=hi, lo90=lo90, hi90=hi90))
for a in ("W", "K", "M", "D"):
    est, lo, hi, lo90, hi90 = boot(t[f"auc_{a}72"] - t[f"auc_{a}24"], strata, 2)
    out.append(dict(window="72-24", pair=a, item="auc", n=len(t), est=est, lo=lo, hi=hi, lo90=lo90, hi90=hi90))
d = pd.DataFrame(out)
d.to_csv(R + "e52_diff.csv", index=False)
print(s.round(3).to_string(), d.round(4).to_string(), t[["share_24", "share_72"]].mean(), sep="\n")
