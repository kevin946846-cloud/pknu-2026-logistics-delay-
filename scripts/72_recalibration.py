"""E8: 기한이 모두 지난 과거 코호트로 하는 수준 재보정과 비용 (docs/plan_E3_E8.md).

판단 시점 τ 마다, 같은 데이터(LaDe 는 같은 도시)의 앞선 판단 시점 테스트 코호트 중
'판단 시점 + 테스트 창 + 그 코호트의 약속 기간 최대값 ≤ τ' 인 코호트, 즉 τ 에 기한이 모두 지나 라벨이 확정된 코호트를 쓴다.
그중 가장 최근 4개를 모아 (i) 로짓 절편, (ii) 로짓 절편 + 기울기를 맞추고 τ 의 예측에 적용한다. τ 의 라벨은 쓰지 않는다.
쓸 코호트가 없는 τ 는 비교에서 뺀다(보정 전 값도 같은 τ 에서만 비교).

사용: python scripts/72_recalibration.py  →  outputs/e8_recal.csv, outputs/e8_recal_by_tau.csv
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss

ROOT = Path(__file__).resolve().parents[1]
O = ROOT / "outputs"
CS, PHI, LAST = (0.02, 0.05, 0.1, 0.2, 0.3), 0.5, 4
# 데이터별 (시간 단위, 테스트 창)
UNIT = {"boston": ("D", 7), "olist_A": ("D", 7), "meituan": ("min", 30), "lade": ("h", 5)}


def align(a, b, cols):
    """같은 (data, tau) 안에서 행 순서가 같은 두 예측표를 붙인다. y 가 같은지 확인."""
    out = []
    for key, g in a.groupby(["data", "tau"], sort=False):
        h = b[(b.data == key[0]) & (b.tau == key[1])]
        if len(h) != len(g) or not np.array_equal(h.y.to_numpy(), g.y.to_numpy()):
            raise ValueError(f"정렬 불일치 {key}: {len(g)} vs {len(h)}")
        g = g.copy()
        for c in cols:
            g[c] = h[c].to_numpy()
        out.append(g)
    return pd.concat(out, ignore_index=True)


def load():
    sets = {}
    b = pd.read_parquet(O / "pred_all_boston.parquet")
    e5 = pd.read_parquet(O / "e5_pred_boston.parquet").assign(data="boston")
    sets["boston"] = align(b, e5, ["e", "wK_02"])
    o = pd.read_parquet(O / "pred_all_olist_K.parquet").drop(columns=["known"]).rename(columns={"known_K": "known"})
    e5 = pd.read_parquet(O / "e5_pred_olist.parquet").assign(data="olist_A")
    sets["olist_A"] = align(o, e5, ["e", "wK_02"])
    m = pd.read_parquet(O / "pred_all_meituan.parquet")
    e5 = pd.read_parquet(O / "e5_pred_meituan.parquet").assign(data="meituan")
    sets["meituan"] = align(m.drop(columns=["e"]), e5, ["e", "wK_02"])
    if os.environ.get("SKIP_LADE") == "1":
        return sets
    la = pd.read_parquet(O / "pred_lade.parquet")
    e5 = pd.read_parquet(O / "e5_pred_lade.parquet")
    e5["data"] = "lade_" + e5.group
    la = align(la, e5, ["e", "wK_02"])
    # 위험 모형(dth_dl)은 도시마다 적격 판단 시점의 4번째마다만 있다(docs/plan_E3_E8.md). 그 부분집합의 값만 붙이고 나머지는 NaN.
    dl = pd.read_parquet(O / "pred_lade_dth_dl.parquet")
    sub = lade_subset(e5)
    la["dth_dl"] = np.nan
    for (data, tau), g in la.groupby(["data", "tau"]):
        if (data, tau) not in sub:
            continue
        h = dl[(dl.data == data) & (dl.tau == tau)]
        if len(h) == len(g) and np.array_equal(h.y.to_numpy(), g.y.to_numpy()):
            la.loc[g.index, "dth_dl"] = h.dth_dl.to_numpy()
    sets["lade"] = la
    return sets


def lade_subset(e5):
    """도시마다 적격 판단 시점을 시간 순서로 세어 0, 4, 8, ... 번째."""
    keep = set()
    for data, g in e5[["data", "tau"]].drop_duplicates().groupby("data"):
        taus = sorted(g.tau, key=pd.Timestamp)
        keep |= {(data, t) for i, t in enumerate(taus) if i % 4 == 0}
    return keep


def fit_int(z, y):
    f = lambda a: expit(z + a).sum() - y.sum()
    return brentq(f, -20, 20) if 0 < y.sum() < len(y) else 0.0


def cost_saving(y, p, c):
    act = PHI * p > c
    base = y.mean()
    return 1 - (c * act + y * (1 - PHI * act)).mean() / base


def mbb(v, L=3, B=4000, rng=np.random.default_rng(0)):
    n = len(v)
    if n < 2:
        return np.nan, np.nan
    k = int(np.ceil(n / L))
    bs = []
    for _ in range(B):
        st = rng.integers(0, max(n - L + 1, 1), k)
        bs.append(v[np.concatenate([np.arange(s, min(s + L, n)) for s in st])[:n]].mean())
    return np.quantile(bs, [0.025, 0.975])


def main():
    sets = load()
    rows = []
    for name, d in sets.items():
        unit, tw = UNIT[name]
        models = [m for m in ("censored", "arrived", "known", "wK_02", "dth_dl") if m in d]
        d = d.copy()
        d["ts"] = pd.to_datetime(d.tau)
        for data, g in d.groupby("data"):
            taus = sorted(g.ts.unique())
            info = {t: (g[g.ts == t], t + pd.Timedelta(tw, unit=unit) + pd.Timedelta(g[g.ts == t].e.max(), unit=unit)) for t in taus}
            for t in taus:
                ready_all = [s for s in taus if s < t and info[s][1] <= t]
                cur = info[t][0]
                y = cur.y.to_numpy()
                if not ready_all or y.sum() == 0:
                    continue
                for mname in models:
                    # 그 모형의 예측이 있는 코호트만 보정에 쓴다(LaDe 위험 모형은 부분집합에만 있음)
                    ready = [s for s in ready_all if not info[s][0][mname].isna().any()][-LAST:]
                    if cur[mname].isna().any() or not ready:
                        continue
                    cal = pd.concat([info[s][0] for s in ready])
                    yc = cal.y.to_numpy()
                    zc = logit(np.clip(cal[mname].to_numpy(), 1e-4, 1 - 1e-4))
                    z = logit(np.clip(cur[mname].to_numpy(), 1e-4, 1 - 1e-4))
                    variants = {"none": cur[mname].to_numpy(), "intercept": expit(z + fit_int(zc, yc))}
                    if 0 < yc.sum() < len(yc):
                        lr = LogisticRegression(C=1e6, max_iter=1000).fit(zc[:, None], yc)
                        variants["int_slope"] = lr.predict_proba(z[:, None])[:, 1]
                    else:
                        variants["int_slope"] = variants["intercept"]
                    for v, p in variants.items():
                        r = dict(set=name, data=data, tau=str(t), model=mname, calib=v, n_cal_cohorts=len(ready),
                                 brier=brier_score_loss(y, p), pcoc=float(p.mean() / y.mean()))
                        for c in CS:
                            r[f"save_c{c}"] = cost_saving(y, p, c)
                        rows.append(r)
        print(name, "done", flush=True)
    bt = pd.DataFrame(rows)
    bt.to_csv(O / "e8_recal_by_tau.csv", index=False)
    summ = []
    for (st, m, v), g in bt.groupby(["set", "model", "calib"]):
        g = g.sort_values(["data", "tau"])
        r = dict(set=st, model=m, calib=v, n_taus=len(g), brier=g.brier.mean(), pcoc_median=g.pcoc.median())
        for c in CS:
            vals = g[f"save_c{c}"].to_numpy()
            r[f"save_c{c}"] = vals.mean()
            r[f"loss_frac_c{c}"] = float((vals < 0).mean())
        lo, hi = mbb(g["save_c0.05"].to_numpy())
        r["save_c0.05_lo"], r["save_c0.05_hi"] = lo, hi
        summ.append(r)
    s = pd.DataFrame(summ)
    s.to_csv(O / "e8_recal.csv", index=False)
    print(s[["set", "model", "calib", "n_taus", "pcoc_median", "save_c0.05", "save_c0.05_lo", "save_c0.05_hi",
             "loss_frac_c0.05"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
