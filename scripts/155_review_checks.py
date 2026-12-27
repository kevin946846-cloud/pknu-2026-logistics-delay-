"""E35-B, C(docs/plan_E35_review.md). 작업 폴더 outputs/e33, tuned/ 의 예측에서 results/tuned/e35_*.csv 를 만든다."""
import glob, importlib.util
import numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import t as tdist
from sklearn.metrics import roc_auc_score as A
s = importlib.util.spec_from_file_location("s100", "scripts/100_e15_summary.py"); S = importlib.util.module_from_spec(s); s.loader.exec_module(S); S.BLOCK["philly"] = 7
OUT = Path("results/tuned"); CF = ["63/100", "63/300", "15/100", "15/300", "7/100", "7/300"]
# B. LaDe: 같은 57시점에서 E32(12시간)와 E33(24시간)
o = pd.read_csv("results/followup/e32_lade.csv"); key = set(zip(o.data, pd.to_datetime(o.tau))); rows = []
for f in sorted(glob.glob("outputs/e33/lade__*.parquet")):
    g = pd.read_parquet(f); c, t = g.data.iat[0].replace("lade_", ""), pd.Timestamp(g.tau.iat[0])
    for i in range(6): rows.append(dict(set="lade", data=c, tau=t, i=i, inn=(c, t) in key, WM=A(g.y, g[f"W_{i}"]) - A(g.y, g[f"M_{i}"]), WK=A(g.y, g[f"W_{i}"]) - A(g.y, g[f"K_{i}"])))
r = pd.DataFrame(rows); b = []; rng = np.random.default_rng(S.SEED)
o = o.assign(set="lade", tau=pd.to_datetime(o.tau)); o["x"] = o.auc_W - o.auc_M; v = S.ci(o, "x", 2, rng); b.append(("E32, 12 h bins", "7/300", len(o), *v[:3]))
for i in range(6):
    for lab, q in (("same 57 dates", r[(r.i == i) & r.inn]), ("all dates", r[r.i == i])): v = S.ci(q.assign(x=q.WM), "x", 2, rng); b.append((f"E33, 24 h bins, {lab}", CF[i], len(q), *v[:3]))
b = pd.DataFrame(b, columns=["run", "setting", "n", "WM", "lo", "hi"]); b.to_csv(OUT / "e35_lade_bins.csv", index=False); print(b.round(4).to_string())
# C1. 임의효과 평균의 Hartung-Knapp 구간
m = pd.read_csv("tuned/results/followup/e15_summary.csv"); out = []
for k in ("WK", "WM"):
    y = m[k].to_numpy(); se = (m[k + "_hi"] - m[k + "_lo"]).to_numpy() / 3.92; w = 1 / se**2; mu = (w * y).sum() / w.sum(); Q = (w * (y - mu)**2).sum(); n = len(y); t2 = max(0, (Q - n + 1) / (w.sum() - (w**2).sum() / w.sum())); w = 1 / (se**2 + t2); mu = (w * y).sum() / w.sum(); h = tdist.ppf(.975, n - 1) * np.sqrt((w * (y - mu)**2).sum() / (n - 1) / w.sum()); out.append(dict(contrast=k, mean=mu, lo=mu - h, hi=mu + h))
pd.DataFrame(out).to_csv(OUT / "e35_meta_hk.csv", index=False); print(pd.DataFrame(out).round(4))
# C2. LaDe: 같은 날짜의 도시를 함께 뽑는 블록 부트스트랩
t = pd.read_csv("tuned/results/followup/e15_by_tau.csv"); q = t[t.set == "lade"]; days = np.array(sorted(q.tau.unique())); G = {d: g for d, g in q.groupby("tau")}; out = []; rng = np.random.default_rng(S.SEED)
for k, a, c in (("WK", "auc_W", "auc_K"), ("WM", "auc_W", "auc_M"), ("rec10 WK", "rec10_W", "rec10_K")):
    sm = np.array([(G[d][a] - G[d][c]).sum() for d in days]); n = np.array([len(G[d]) for d in days]); r_ = dict(contrast=k, days=len(days), mean=sm.sum() / n.sum())
    for L in (2, 7): st = rng.integers(0, len(days) - L + 1, (4000, int(np.ceil(len(days) / L)))); ix = (st[..., None] + np.arange(L)).reshape(4000, -1)[:, :len(days)]; z = sm[ix].sum(1) / n[ix].sum(1); r_[f"lo{L}"], r_[f"hi{L}"] = np.quantile(z, [.025, .975])
    out.append(r_)
pd.DataFrame(out).to_csv(OUT / "e35_lade_days.csv", index=False); print(pd.DataFrame(out).round(4).to_string())
# C3. 분류기에 대한 포착률의 차(상위 10%)와 개입 1,000건당 추가로 포착한 지연
c = pd.concat([pd.read_csv(f) for f in glob.glob("tuned/outputs/e15c/*.csv")]); t["k"] = t.data + t.tau.astype(str).str[:19]; c["k"] = c.data + c.tau.astype(str).str[:19]; j = t.merge(c[["set", "k", "rec10_cK", "rec10_cM"]], on=["set", "k"], how="left"); assert j.rec10_cK.notna().all(), j[j.rec10_cK.isna()].head(); out = []; rng = np.random.default_rng(S.SEED)
for n_, g in j.groupby("set", sort=False):
    r_ = dict(set=n_, n=len(g))
    for k, x in (("WcK", g.rec10_W - g.rec10_cK), ("WcM", g.rec10_W - g.rec10_cM), ("cMcK", g.rec10_cM - g.rec10_cK), ("p1000", (g.rec10_W - g.rec10_K) * g.late / .1 * 1000)): v = S.ci(g.assign(x=x), "x", S.BLOCK[n_], rng); r_[k], r_[k + "_lo"], r_[k + "_hi"] = v[:3]
    out.append(r_)
pd.DataFrame(out).to_csv(OUT / "e35_clf_capture.csv", index=False); print(pd.DataFrame(out).round(4).T.to_string())
