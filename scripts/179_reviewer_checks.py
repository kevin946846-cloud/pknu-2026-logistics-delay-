"""투고 전 검토 의견에 따른 점검(docs/plan_E46_heterogeneity_brier.md, 결과를 본 뒤 추가, 새 학습 없음)
1) 이질성: tau, I2, Q, 95% 예측구간  → results/tuned/e46_het.csv
2) 표본 효과와 설정 효과의 분리      → results/tuned/e46_split.csv
3) Brier 분해(CORP: 오보정 - 판별 + 불확실성) → results/tuned/e46_brier.csv
사용: python scripts/179_reviewer_checks.py   2)의 DC와 3)은 건별 예측(outputs/e33, outputs/e40)이 있어야 한다."""
import glob
import numpy as np, pandas as pd
from scipy.stats import chi2, t as T
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score as A
R = "results/tuned/"; SETS = ["boston", "boston2023", "philly", "meituan", "olist2018", "olist2017", "lade"]
BLOCK = {"boston": 3, "boston2023": 3, "meituan": 3, "olist2018": 5, "olist2017": 3, "philly": 7, "lade": 2, "dc": 7}; B = 2000


def pm_tau2(y, se):  # Paule-Mandel: 정밀도가 크게 다른 자료에서 DerSimonian-Laird 보다 덜 작게 나온다(E49)
    from scipy.optimize import brentq
    q = lambda t: (lambda w: (w * (y - (w * y).sum() / w.sum())**2).sum() - len(y) + 1)(1 / (se**2 + t)); return brentq(q, 0, 10 * np.var(y) + 1e-6) if q(0) > 0 else 0.


def het(y, se, dl=False):
    w = 1 / se**2; mu = (w * y).sum() / w.sum(); Q = (w * (y - mu)**2).sum(); k = len(y); t2 = max(0, (Q - k + 1) / (w.sum() - (w**2).sum() / w.sum())) if dl else pm_tau2(y, se); w = 1 / (se**2 + t2); mu = (w * y).sum() / w.sum()
    s2 = (w * (y - mu)**2).sum() / (k - 1) / w.sum(); h = T.ppf(.975, k - 1) * s2**.5; p = T.ppf(.975, k - 2) * (t2 + s2)**.5
    return dict(k=k, mean=mu, lo=mu - h, hi=mu + h, tau=t2**.5, I2=max(0, 1 - (k - 1) / Q), Q=Q, pQ=chi2.sf(Q, k - 1), pi_lo=mu - p, pi_hi=mu + p)


sm = pd.read_csv(R + "main/e15_summary.csv").set_index("set"); cl = pd.read_csv(R + "e36_sample_model.csv").set_index("set"); out = []
SRC = {"boston": "b", "boston2023": "b", "olist2018": "o", "olist2017": "o"}
for lab, q, k in (("W-K", sm, "WK"), ("W-M", sm, "WM"), ("cM-cK", cl, "cMcK")):
    q = q.loc[SETS]; y, se = q[k], (q[k + "_hi"] - q[k + "_lo"]) / 3.92; out.append(dict(contrast=lab, unit="data set", **het(y.to_numpy(), se.to_numpy()))); out.append(dict(contrast=lab, unit="data set, DL", **het(y.to_numpy(), se.to_numpy(), True)))
    g = [SRC.get(i, i) for i in y.index]; w = 1 / se**2; out.append(dict(contrast=lab, unit="source", **het(((w * y).groupby(g).sum() / w.groupby(g).sum()).to_numpy(), (w.groupby(g).sum()**-.5).to_numpy())))
o = pd.DataFrame(out); o.to_csv(R + "e46_het.csv", index=False); print(o.round(4).to_string())


def boot(strata, block, rng):  # 층(도시) 안에서 이동 블록으로 뽑은 시점 색인, (B, 전체 시점 수)
    parts = []
    for ix in strata: n = len(ix); nb = int(np.ceil(n / block)); parts.append(ix[(rng.integers(0, max(n - block, 0) + 1, (B, nb))[..., None] + np.arange(block)).reshape(B, -1)[:, :n] % n])
    return np.concatenate(parts, 1)


def load(name):
    if name == "dc":
        ch = pd.read_csv(R + "e40_choice.csv"); ch = ch[ch.rule == "logloss"].set_index("tau"); F = [pd.read_parquet(f) for f in sorted(glob.glob("outputs/e40/*.parquet"))]; return [(g, {a: int(ch.loc[str(g.tau.iat[0])[:10], a]) for a in ("W", "K", "M", "cK", "cM")}, "dc") for g in F]
    ch = pd.concat([pd.read_csv(R + f) for f in ("e33_choice.csv", "e33_choice_philly.csv")]).drop_duplicates(["set", "data", "tau"]); ch = ch[ch.set == name].copy(); ch["k"] = ch.data.astype(str) + "|" + ch.tau.astype(str).str[:19]; ch = ch.set_index("k"); F = [pd.read_parquet(f) for f in sorted(glob.glob(f"outputs/e33/{name}__*.parquet"))]
    F.sort(key=lambda g: (str(g.data.iat[0]), str(g.tau.iat[0]))); return [(g, {a: int(ch.loc[f"{g.data.iat[0]}|{str(g.tau.iat[0])[:19]}", "c_" + a]) for a in ("W", "K", "M", "cK", "cM")}, str(g.data.iat[0])) for g in F]


SP, BR = [], []; PAIR = (("W", "K"), ("W", "M"), ("cM", "cK")); MOD = ("W", "M", "K", "cM", "cK"); by = pd.read_csv(R + "main/e15_brier.csv").set_index("set")
for name in SETS + ["dc"]:
    D = load(name); n = len(D); city = np.array([d[2] for d in D]); ix = boot([np.flatnonzero(city == c) for c in dict.fromkeys(city)], BLOCK[name], np.random.default_rng(20270101)); q = lambda x: np.quantile(x[ix].mean(1), [.025, .975])
    for a, b in PAIR:
        M = np.array([[A(g.y, g[f"{s}_{c[t]}"]) for s in (a, b) for t in (a, b)] for g, c, _ in D])  # [a|ca, a|cb, b|ca, b|cb]
        tot = M[:, 0] - M[:, 3]; samp = ((M[:, 0] - M[:, 2]) + (M[:, 1] - M[:, 3])) / 2; conf = tot - samp; r = dict(set=name, pair=a + "-" + b, n=n, same=np.mean([c[a] == c[b] for _, c, _ in D]))
        for l, x in (("tot", tot), ("samp", samp), ("conf", conf), ("samp_ca", M[:, 0] - M[:, 2]), ("samp_cb", M[:, 1] - M[:, 3])): r[l] = x.mean(); r[l + "_lo"], r[l + "_hi"] = q(x)
        SP.append(r)
    y = np.concatenate([g.y.to_numpy(float) for g, *_ in D]); j = np.repeat(np.arange(n), [len(g) for g, *_ in D]); w = 1 / np.array([len(g) for g, *_ in D])[j]; res, bs = {}, {}
    cnt = np.zeros((B, n)); np.add.at(cnt, (np.repeat(np.arange(B), n), ix.ravel()), 1); cnt = cnt[:500]
    def dec(sw, swy, p, br): W_ = sw.sum(); m = swy.sum() / W_; c = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(p, np.divide(swy, sw, out=np.zeros_like(sw), where=sw > 0), sw).predict(p); cal = (swy - 2 * c * swy + c * c * sw).sum() / W_; unc = m - m * m; return br - cal, unc - cal, unc
    for a in MOD:
        p = np.concatenate([g[f"{a}_{c[a]}"].to_numpy(float) for g, c, _ in D]); brt = np.bincount(j, w * (p - y)**2, n); e = np.unique(np.quantile(p, np.linspace(0, 1, 1001))); k = np.clip(np.searchsorted(e, p, "right") - 1, 0, len(e) - 1); nb = len(e)
        full = dec(w, w * y, p, brt.mean()); SW = np.bincount(j * nb + k, w, n * nb).reshape(n, nb); SY = np.bincount(j * nb + k, w * y, n * nb).reshape(n, nb)
        res[a] = (brt.mean(), *full); bs[a] = np.array([dec(v @ SW, v @ SY, e, v @ brt / n) for v in cnt])
    r = dict(set=name, n=n, unc=res["W"][3])
    for a in MOD: r.update({"br_" + a: res[a][0], "mcb_" + a: res[a][1], "dsc_" + a: res[a][2]})
    for a, b in PAIR:
        for i, l in ((0, "mcb"), (1, "dsc")): x = bs[a][:, i] - bs[b][:, i]; r[f"{l}_{a}{b}"] = res[a][i + 1] - res[b][i + 1]; r[f"{l}_{a}{b}_lo"], r[f"{l}_{a}{b}_hi"] = np.quantile(x, [.025, .975])
    if name in by.index: r["chk"] = max(abs(res[a][0] - by.loc[name, a]) for a in "WMK")
    BR.append(r); print(name, "done", r.get("chk"), flush=True)
s = pd.DataFrame(SP); s.to_csv(R + "e46_split.csv", index=False); b = pd.DataFrame(BR); b.to_csv(R + "e46_brier.csv", index=False); pd.set_option("display.width", 250); print(s.round(4).to_string()); print(b.round(4).T.to_string())
