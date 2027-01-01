"""E42 요약(docs/plan_E42_classifier_baselines.md). 입력 outputs/e42, e33, e40 → results/tuned/e42_summary.csv, e42_by_tau.csv, e42_choice.csv
설정은 표본별로 과거의 확정된 평가 건의 로그 손실로 고른다(scripts/147 과 같은 규칙). 사용: python scripts/170_clf_baselines_summary.py"""
import glob, importlib.util, os
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score as A
s = importlib.util.spec_from_file_location("s100", "scripts/100_e15_summary.py"); S = importlib.util.module_from_spec(s); s.loader.exec_module(S)
BL = {**S.BLOCK, "philly": 7, "dc": 7}; HOR = {**S.HOR, "dc": 7}; NEW, OLD, ONE = ("cKw", "cImp"), ("W", "K", "M", "cK", "cM"), ("lK", "lM", "lKw"); rows, pk = [], []
rec = lambda y, p: y[np.argsort(-p, kind="stable")[:max(1, int(np.ceil(len(y) * .1)))]].sum() / y.sum()
for name in BL:
    fs = sorted(glob.glob(f"outputs/e42/{name}__*.parquet"))
    if not fs: continue
    D = []
    for f in fs:
        g = pd.read_parquet(f); r = pd.read_parquet(Path("outputs/e40") / (str(g.tau.iat[0]) + ".parquet") if name == "dc" else Path("outputs/e33") / Path(f).name); assert (r.y.to_numpy() == g.y.to_numpy()).all()
        D.append((pd.concat([g, r[[f"{a}_{i}" for a in OLD for i in range(6)]]], axis=1), pd.Timestamp(str(g.tau.iat[0])), g.data.iat[0]))
    for city in sorted({q[2] for q in D}):
        Q = sorted([q for q in D if q[2] == city], key=lambda q: q[1]); y = np.concatenate([q[0].y for q in Q]); mat = np.concatenate([(q[1] + pd.to_timedelta(HOR[name] + q[0].e, unit=S.UNIT.get(name, "D"))).to_numpy().astype("datetime64[ns]") for q in Q])
        LL = {}
        for a in NEW + OLD:
            for i in range(6): p = np.clip(np.concatenate([q[0][f"{a}_{i}"] for q in Q]).astype(float), 1e-6, 1 - 1e-6); LL[a, i] = -(y * np.log(p) + (1 - y) * np.log1p(-p))
        for g, tau, _ in Q:
            m = mat <= np.datetime64(tau); ok = m.sum() >= 200 and y[m].sum() >= 10; o = dict(set=name, data=city, tau=str(g.tau.iat[0]), n=len(g), late=g.y.mean(), n_pend=g.n_pend.iat[0], wmax=g.wmax.iat[0]); c = dict(set=name, data=city, tau=o["tau"]); b = (g.e >= {"meituan": 120, "lade": 24}.get(name, 90)).to_numpy()
            for a in NEW + OLD + ONE:
                if a in ONE: p = g[a].to_numpy(float)
                else: k = int(np.argmin([LL[a, i][m].mean() for i in range(6)])) if ok else 3; c[a] = k; p = g[f"{a}_{k}"].to_numpy(float)
                o["auc_" + a], o["sum_" + a], o["rec_" + a], o["bey_" + a] = A(g.y, p), p.sum(), rec(g.y.to_numpy(), p), p[b].sum()
            o["nbey"] = int(b.sum()); rows.append(o); pk.append(c)
if not rows: raise SystemExit("outputs/e42 가 없습니다(169번을 먼저 실행). 저장된 결과는 그대로 둡니다.")
t = pd.DataFrame(rows); t.to_csv("results/tuned/e42_by_tau.csv", index=False); pd.DataFrame(pk).to_csv("results/tuned/e42_choice.csv", index=False); rng, out = np.random.default_rng(S.SEED), []
C = [("cM", "cK"), ("cKw", "cK"), ("cM", "cKw"), ("cImp", "cK"), ("cImp", "cM"), ("W", "cImp"), ("W", "cKw"), ("lM", "lK"), ("lKw", "lK"), ("lM", "lKw"), ("cM", "lM")]
for name, g in t.groupby("set", sort=False):
    o = dict(set=name, n_tau=len(g)); L_ = (g.late * g.n).sum()
    for a in NEW + OLD + ONE: o["auc_" + a], o["lvl_" + a], o["rec_" + a], o["bey_" + a] = g["auc_" + a].mean(), g["sum_" + a].sum() / L_, g["rec_" + a].mean(), g["bey_" + a].sum() / max(g.nbey.sum(), 1)
    for a, b in C: k = f"{a}-{b}"; o[k], o[k + "_lo"], o[k + "_hi"], o[k + "_lo90"], o[k + "_hi90"], *_ = S.ci(g.assign(x=g["auc_" + a] - g["auc_" + b]), "x", BL[name], rng)
    for a, b in (("cM", "cKw"), ("cImp", "cK"), ("cKw", "cK")): k = f"rec {a}-{b}"; o[k], o[k + "_lo"], o[k + "_hi"], *_ = S.ci(g.assign(x=g["rec_" + a] - g["rec_" + b]), "x", BL[name], rng)
    out.append(o)
r = pd.DataFrame(out).set_index("set"); r.to_csv("results/tuned/e42_summary.csv"); pd.set_option("display.width", 250); pd.set_option("display.max_columns", 50)
print(r[["n_tau"] + ["auc_" + a for a in NEW + OLD + ONE]].round(3).to_string()); print(r[["lvl_" + a for a in NEW + OLD + ONE]].round(2).to_string()); print(r[["bey_" + a for a in NEW + OLD + ONE]].round(4).to_string())
print(pd.DataFrame({f"{a}-{b}": [f"{x:+.3f} [{l:+.3f},{h:+.3f}]" for x, l, h in zip(r[f"{a}-{b}"], r[f"{a}-{b}_lo"], r[f"{a}-{b}_hi"])] for a, b in C}, index=r.index).T.to_string())
