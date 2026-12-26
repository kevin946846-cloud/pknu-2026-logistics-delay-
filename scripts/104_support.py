"""E15 보조(결과를 본 뒤 추가): 약속 기간이 학습 창 안에 있는 테스트 건(e < L, 정리 1 의 G(e) > 0)만으로 다시 잰 비교와,
분류기(cK, cM)·예측 E 의 판단 시점별 집계. 출력: results/followup/e15_support.csv, e15_classifier.csv"""
import glob, importlib.util
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
s = importlib.util.spec_from_file_location("s100", "scripts/100_e15_summary.py"); S = importlib.util.module_from_spec(s); s.loader.exec_module(S)
pd.set_option("display.width", 250, "display.max_columns", 50)
rng = np.random.default_rng(S.SEED); D = S.load(); rows, crow = [], []
by = pd.read_csv("results/followup/e15_by_tau.csv")
for name, d in D.items():
    L = S.WIN[name] if S.WIN[name] else (pd.to_datetime(d.tau) - pd.Timestamp("2018-01-08")).dt.days
    d = d.assign(inn=d.e < L); rec = []
    for (c, tau), g in d.groupby(["data", "tau"]):
        v = g[g.inn]
        if v.y.sum() < 5 or (1 - v.y).sum() < 5: continue
        a = {k: roc_auc_score(v.y, v[k]) for k in "WKMD"}
        rec.append(dict(data=c, tau=tau, WK=a["W"] - a["K"], MK=a["M"] - a["K"], WM=a["W"] - a["M"]))
    t = pd.DataFrame(rec); o = dict(set=name, share_beyond=1 - d.inn.mean(), n_tau=len(t))
    for k in ("WK", "MK", "WM"):
        o[k], o[k + "_lo"], o[k + "_hi"], o[k + "_lo90"], o[k + "_hi90"], *_ = S.ci(t, k, S.BLOCK[name], rng)
    rows.append(o)
    fs = glob.glob(f"outputs/e15c/{name}__*.csv")
    if fs:
        c = pd.concat(map(pd.read_csv, fs)); c["key"] = c.dt if "dt" in c else c.tau; c["data"] = c["data"] if "data" in c else name
        b = by[by.set == name].assign(tau=lambda x: x.tau.astype(str)); m = b.merge(c[["data", "key", "auc_cK", "auc_cM", "pcoc_cK", "pcoc_cM"]].astype({"key": str}), left_on=["data", "tau"], right_on=["data", "key"])
        o = dict(set=name, n=len(m), of=len(b), **{x: m["auc_" + x].mean() for x in ("cK", "cM", "W", "M", "K")}, KltM=(m.pcoc_K < m.pcoc_M).mean(), DltK=(m.pcoc_D < m.pcoc_K).mean())
        for nm, x in (("cMcK", m.auc_cM - m.auc_cK), ("WcM", m.auc_W - m.auc_cM), ("WcK", m.auc_W - m.auc_cK), ("McM", m.auc_M - m.auc_cM)):
            o[nm], o[nm + "_lo"], o[nm + "_hi"], *_ = S.ci(m.assign(x=x), "x", S.BLOCK[name], rng)
        crow.append(o)
r = pd.DataFrame(rows); r.to_csv("results/followup/e15_support.csv", index=False); print(r.round(4).to_string())
c = pd.DataFrame(crow); c.to_csv("results/followup/e15_classifier.csv", index=False); print(c.round(4).to_string())
