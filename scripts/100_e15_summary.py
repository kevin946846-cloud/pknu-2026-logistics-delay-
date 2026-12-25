"""E15·E16·E17b 요약(docs/plan_E15_full_decomp.md, docs/plan_E17_theory_check.md).
입력: outputs/e15/*.parquet 와 저장된 W 예측. 출력: results/followup/e15_summary.csv, e15_by_tau.csv, e15_meta.csv,
      e16_capacity.csv, e16_oot.csv, e17b_strata.csv
"""
import glob
import re

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr
from sklearn.metrics import brier_score_loss, roc_auc_score

R = "results/followup"
B, SEED = 4000, 20261226
BLOCK = {"boston": 3, "boston2023": 3, "meituan": 3, "olist2018": 5, "olist2017": 3, "philly": 13, "lade": 2}
WP = {"boston": "pred_all_boston", "boston2023": "pred_boston2023", "meituan": "pred_dth_meituan",
      "olist2018": "pred_dth_olist", "olist2017": "pred_olist2017", "philly": "pred_philly"}
WIN = {"boston": 90, "boston2023": 90, "meituan": 120, "olist2018": None, "olist2017": 90, "philly": 90, "lade": 24}
HOR = {"boston": 7, "boston2023": 7, "meituan": 30, "olist2018": 7, "olist2017": 7, "philly": 7, "lade": 5}
UNIT = {"meituan": "min", "lade": "h"}
PHI, CS = 0.5, (0.02, 0.05, 0.1, 0.2)


def load():
    out = {}
    for name in BLOCK:
        fs = sorted(glob.glob(f"outputs/e15/{name}__*.parquet"))
        if not fs:
            continue
        d = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
        if name in WP:
            w = pd.read_parquet(f"outputs/{WP[name]}.parquet", columns=["tau", "y", "dth_dl"])
            w["tau"] = w.tau.astype(str)
            parts = []
            for tau, g in d.groupby("tau", sort=True):
                v = w[w.tau == tau]
                assert len(v) == len(g) and (v.y.to_numpy() == g.y.to_numpy()).all(), (name, tau)
                parts.append(g.assign(W=v.dth_dl.to_numpy()))
            d = pd.concat(parts, ignore_index=True)
        else:
            d = d.sort_values(["data", "tau"], kind="stable").reset_index(drop=True)
        out[name] = d
        print(name, d.groupby("data").tau.nunique().to_dict())
    return out


def draws(groups, block, rng):
    """groups: 판단 시점별 값의 배열 목록(층). 층 안에서 이동 블록 재표집한 전체 평균의 표본."""
    tot, n = np.zeros(B), 0
    for x in groups:
        x = np.asarray(x, float)
        k = len(x)
        nb = int(np.ceil(k / block))
        st = rng.integers(0, max(k - block + 1, 1), size=(B, nb))
        ix = np.minimum((st[:, :, None] + np.arange(block)).reshape(B, -1)[:, :k], k - 1)
        tot += x[ix].sum(1)
        n += k
    return tot / n


def ci(t, col, block, rng):
    t = t.dropna(subset=[col]).sort_values("tau")
    m = draws([g[col].to_numpy() for _, g in t.groupby("data")], block, rng)
    q = np.quantile(m, [.025, .05, .95, .975])
    return t[col].mean(), q[0], q[3], q[1], q[2], m.std(ddof=1), len(t)


def v_bin(pi, auc, c):
    d = np.sqrt(2) * norm.ppf(auc)
    k = np.log(c * (1 - pi) / ((PHI - c) * pi))
    r = (PHI - c) * norm.cdf(d / 2 - k / d) - c * (1 - pi) / pi * norm.cdf(-d / 2 - k / d)
    return r - max(0.0, (PHI * pi - c) / pi)


def e15(D, rng):
    by, rows = [], []
    for name, d in D.items():
        rec = []
        for (city, tau), g in d.groupby(["data", "tau"]):
            r = dict(set=name, data=city, tau=tau, n=len(g), late=g.y.mean())
            for s in "WKMD":
                r["auc_" + s] = roc_auc_score(g.y, g[s])
                r["pcoc_" + s] = g[s].mean() / g.y.mean()
                r["brier_" + s] = brier_score_loss(g.y, g[s].clip(0, 1))
                for q in (5, 10, 20):
                    k = int(np.ceil(len(g) * q / 100))
                    ix = np.argsort(-g[s].to_numpy(), kind="stable")[:k]
                    r[f"rec{q}_{s}"] = g.y.to_numpy()[ix].sum() / g.y.sum()
            rec.append(r)
        t = pd.DataFrame(rec)
        by.append(t)
        o = dict(set=name, n_tau=len(t), late=t.late.mean())
        for s in "WKMD":
            o["auc_" + s], o["pcoc_" + s], o["brier_" + s] = t["auc_" + s].mean(), t["pcoc_" + s].mean(), t["brier_" + s].mean()
            o["pcocmed_" + s] = t["pcoc_" + s].median()
        for a, b in (("W", "K"), ("M", "K"), ("W", "M"), ("K", "D"), ("W", "D")):
            t["x"] = t["auc_" + a] - t["auc_" + b]
            est, lo, hi, l90, h90, se, _ = ci(t, "x", BLOCK[name], rng)
            o.update({f"{a}{b}": est, f"{a}{b}_lo": lo, f"{a}{b}_hi": hi, f"{a}{b}_lo90": l90, f"{a}{b}_hi90": h90,
                      f"{a}{b}_se": se, f"{a}{b}_wins": int((t.x > 0).sum())})
        o["WM_verdict"] = ("equivalent" if o["WM_lo90"] > -.01 and o["WM_hi90"] < .01 else "") + \
                          ("+different" if o["WM_lo"] > 0 or o["WM_hi"] < 0 else "")
        o["WM_verdict"] = o["WM_verdict"] or "inconclusive"
        rows.append(o)
    s, t = pd.DataFrame(rows), pd.concat(by)
    s.to_csv(f"{R}/e15_summary.csv", index=False)
    t.drop(columns="x", errors="ignore").to_csv(f"{R}/e15_by_tau.csv", index=False)
    meta = []
    for c in ("WK", "MK", "WM", "KD", "WD"):
        y, v = s[c].to_numpy(), s[c + "_se"].to_numpy() ** 2
        w = 1 / v
        mu = (w * y).sum() / w.sum()
        Q = (w * (y - mu) ** 2).sum()
        t2 = max(0, (Q - len(y) + 1) / (w.sum() - (w ** 2).sum() / w.sum()))
        w = 1 / (v + t2)
        mu, se = (w * y).sum() / w.sum(), (1 / w.sum()) ** .5
        meta.append(dict(contrast=c, k=len(y), mean=mu, lo=mu - 1.96 * se, hi=mu + 1.96 * se, tau=t2 ** .5))
    pd.DataFrame(meta).to_csv(f"{R}/e15_meta.csv", index=False)
    return s, t, pd.DataFrame(meta)


def capacity(t, rng):
    rows = []
    for name, g in t.groupby("set", sort=False):
        for q in (5, 10, 20):
            o = dict(set=name, q=q, **{s: g[f"rec{q}_{s}"].mean() for s in "WKMD"})
            for a, b in (("W", "K"), ("M", "K"), ("K", "D"), ("W", "M")):
                est, lo, hi, *_ = ci(g.assign(x=g[f"rec{q}_{a}"] - g[f"rec{q}_{b}"]), "x", BLOCK[name], rng)
                o.update({a + b: est, a + b + "_lo": lo, a + b + "_hi": hi})
            rows.append(o)
    r = pd.DataFrame(rows)
    r.to_csv(f"{R}/e16_capacity.csv", index=False)
    return r


def saving(y, a, c):
    return 1 - (c * a + y * (1 - PHI * a)).sum() / y.sum()


def oot(D):
    rows = []
    for name, d in D.items():
        d = d.assign(t=pd.to_datetime(d.tau))
        u = UNIT.get(name, "D")
        d["mat"] = d.t + pd.to_timedelta(HOR[name] + d.e, unit=u)
        for c in CS:
            num, Y = dict(model=0., prob=0., triv=0., orac=0.), 0.
            ns, used = 0, []
            for city, g0 in d.groupby("data"):
                for tau, te in g0.groupby("t"):
                    past = g0[g0.mat <= tau]
                    if len(past) < 200 or past.y.sum() < 10:
                        continue
                    y, p = past.y.to_numpy(), past.W.to_numpy()
                    o = np.argsort(-p, kind="stable")
                    gain = np.cumsum(PHI * y[o] - c)
                    j = int(np.argmax(gain))
                    th = p[o][j] if gain[j] > 0 else np.inf
                    yt, pt = te.y.to_numpy(), te.W.to_numpy()
                    act = dict(model=pt >= th, prob=PHI * pt > c,
                               triv=np.full(len(te), PHI * y.mean() > c))
                    for k, a in act.items():
                        num[k] += (PHI * yt * a - c * a).sum()
                    Y += yt.sum()
                    ns += 1
                    used.append(te)
            if not ns:
                continue
            z = pd.concat(used)
            pi, auc = z.y.mean(), roc_auc_score(z.y, z.W)
            rows.append(dict(set=name, c=c, n_tau=ns, late=pi, auc=auc, trivial=num["triv"] / Y, V_oot=(num["model"] - num["triv"]) / Y,
                             V_prob=(num["prob"] - num["triv"]) / Y, V_bin=v_bin(pi, auc, c)))
    r = pd.DataFrame(rows)
    r.to_csv(f"{R}/e16_oot.csv", index=False)
    return r


def strata(D, rng):
    rows = []
    for name, d in D.items():
        if WIN[name] is None:  # Olist 2018 은 확장 창: 창 길이 = 판단 시점 - 2018-01-15
            w = (pd.to_datetime(d.tau) - pd.Timestamp("2018-01-15")).dt.days
        else:
            w = WIN[name]
        d = d.assign(lng=(d.e / w) >= .25)
        rec = []
        for (city, tau), g in d.groupby(["data", "tau"]):
            r = dict(data=city, tau=tau)
            for nm, s in (("long", g[g.lng]), ("short", g[~g.lng])):
                if s.y.sum() >= 5 and (1 - s.y).sum() >= 5:
                    r[nm] = roc_auc_score(s.y, s.W) - roc_auc_score(s.y, s.M)
                    r[nm + "_WK"] = roc_auc_score(s.y, s.W) - roc_auc_score(s.y, s.K)
            rec.append(r)
        t = pd.DataFrame(rec).reindex(columns=["data", "tau", "long", "short", "long_WK", "short_WK"])
        o = dict(set=name, share_long=d.lng.mean(), n_long=t.long.notna().sum(), n_short=t.short.notna().sum())
        for c in ("long", "short"):
            if t[c].notna().sum() > 3:
                o[c], o[c + "_lo"], o[c + "_hi"], *_ = ci(t, c, BLOCK[name], rng)
        t["x"] = t.long - t.short
        o["n_both"] = int(t.x.notna().sum())
        if o["n_both"] > 3:
            o["diff"], o["diff_lo"], o["diff_hi"], *_ = ci(t, "x", BLOCK[name], rng)
        rows.append(o)
    r = pd.DataFrame(rows)
    r.to_csv(f"{R}/e17b_strata.csv", index=False)
    return r


if __name__ == "__main__":
    pd.set_option("display.width", 260, "display.max_columns", 60)
    rng = np.random.default_rng(SEED)
    D = load()
    s, t, m = e15(D, rng)
    cols = ["set", "n_tau", "late"] + [f"auc_{x}" for x in "WKMD"] + [f"pcoc_{x}" for x in "WKMD"]
    print(s[cols].round(3).to_string())
    for c in ("WK", "MK", "WM", "KD", "WD"):
        print(s[["set", c, c + "_lo", c + "_hi", c + "_lo90", c + "_hi90", c + "_wins"]].round(4).to_string())
    print(s[["set", "WM_verdict"]].to_string()); print(m.round(4).to_string())
    print(capacity(t, rng).round(3).to_string())
    o = oot(D)
    print(o.round(4).to_string()); print("Spearman V_oot,V_bin", spearmanr(o.V_oot, o.V_bin)[0])
    print(strata(D, rng).round(4).to_string())
