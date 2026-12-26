"""E21-3 요약: 분류기와 피처 제거 뒤의 상위 10% 포착률 → results/followup/e21_recall_clf.csv, e21_recall_proxy.csv"""
import glob, importlib.util
import numpy as np, pandas as pd
s = importlib.util.spec_from_file_location("s100", "scripts/100_e15_summary.py"); S = importlib.util.module_from_spec(s); s.loader.exec_module(S)
rng = np.random.default_rng(S.SEED); by = pd.read_csv("results/followup/e15_by_tau.csv"); by["tau"] = by.tau.astype(str); A, B = [], []
for n in ("boston", "boston2023", "philly", "meituan", "olist2018", "olist2017", "lade"):
    c = pd.concat(map(pd.read_csv, glob.glob(f"outputs/e15c2/{n}__*.csv"))); c["key"] = (c.dt if "dt" in c else c.tau).astype(str)
    if "data" not in c: c["data"] = n
    m = by[by.set == n].merge(c[["data", "key", "rec10_cK", "rec10_cM"]], left_on=["data", "tau"], right_on=["data", "key"]); o = dict(set=n, n=len(m), of=int((by.set == n).sum()), cK=m.rec10_cK.mean(), cM=m.rec10_cM.mean())
    o["cMcK"], o["cMcK_lo"], o["cMcK_hi"], *_ = S.ci(m.assign(x=m.rec10_cM - m.rec10_cK), "x", S.BLOCK[n], rng); A.append(o)
for n in ("lade", "meituan"):
    d = pd.read_csv(f"results/followup/e19_{n}.csv"); b = by[by.set == n].copy(); b["data"] = b.data.str.replace("lade_", "")
    m = d.merge(b, on=["data", "tau"]); o = dict(set=n, n=len(m))
    for nm, x in (("before", m.rec10_W - m.rec10_K), ("after", m.rec_W - m.rec_K)): o[nm], o[nm + "_lo"], o[nm + "_hi"], *_ = S.ci(m.assign(x=x), "x", 3, rng)
    B.append(o)
for f, r in (("clf", A), ("proxy", B)): r = pd.DataFrame(r); r.to_csv(f"results/followup/e21_recall_{f}.csv", index=False); print(r.round(4).to_string())
