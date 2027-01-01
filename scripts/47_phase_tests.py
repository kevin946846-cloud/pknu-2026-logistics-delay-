"""반합성 위상도의 검정(5.2절, Table 2): 같은 AFT 에서 censored(surv) − 완료 건만(surv_complete).

입력: results/followup/rq1_main_{uniform,hetero}[_s5_9].csv (30_rq1_semisynthetic.py 산출, 시드 0~9 × 판단 4회)
지표: ΔAUC = AUC(surv) − AUC(surv_complete), ΔBrier = Brier(surv_complete) − Brier(surv) (양수 = 중도절단이 나음)

두 가지 신뢰구간을 낸다.
  1) unit : (시드, 판단 시점) 40단위를 독립으로 보고 재표집 — 원고의 기본 결과
  2) seed : 시드 10개를 군집으로 재표집(한 시드의 판단 4회를 함께 뽑음) — 판단 시점 간 의존을 반영한 민감도
p 값은 재표집 분포가 0 을 넘는 비율로 정한 양측 값(하한 1/B), 48개 검정에 Holm 보정.

실행: python scripts/47_phase_tests.py   → outputs/phase_tests.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results/followup"
OUT = ROOT / "outputs"
OUT.mkdir(parents=True, exist_ok=True)
B = 4000


def load(kind):
    d = pd.concat([pd.read_csv(RES / f"rq1_main_{kind}.csv"), pd.read_csv(RES / f"rq1_main_{kind}_s5_9.csv")])
    d = d[(d.noise == "normal") & d.strategy.isin(["surv", "surv_complete"])]
    w = d.pivot_table(index=["delta", "s", "seed", "tau"], columns="strategy", values=["auc", "brier"])
    out = pd.DataFrame({"auc": w["auc"]["surv"] - w["auc"]["surv_complete"],
                        "brier": w["brier"]["surv_complete"] - w["brier"]["surv"]}).reset_index()
    out["drift"] = "uniform" if kind == "uniform" else "regional"
    return out


def boot(x, groups, rng):
    """평균의 재표집 분포. groups 가 주어지면 군집 단위로 뽑는다."""
    if groups is None:
        idx = rng.integers(0, len(x), size=(B, len(x)))
        return x[idx].mean(1)
    ug = np.unique(groups)
    sums = np.array([x[groups == g].sum() for g in ug])
    cnts = np.array([(groups == g).sum() for g in ug])
    idx = rng.integers(0, len(ug), size=(B, len(ug)))
    return sums[idx].sum(1) / cnts[idx].sum(1)


def holm(p):
    p = np.asarray(p)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = run
    return adj


def main():
    rng = np.random.default_rng(0)
    d = pd.concat([load("uniform"), load("hetero")])
    rows = []
    for (drift, delta, s), g in d.groupby(["drift", "delta", "s"], sort=False):
        for metric in ("auc", "brier"):
            x = g[metric].to_numpy()
            for unit, groups in (("unit", None), ("seed", g.seed.to_numpy())):
                bs = boot(x, groups, rng)
                p = max(1 / B, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))
                rows.append(dict(drift=drift, delta=delta, s=s, metric=metric, resample=unit, mean=x.mean(),
                                 lo=np.quantile(bs, 0.025), hi=np.quantile(bs, 0.975), p=p, n=len(x)))
    r = pd.DataFrame(rows)
    for unit in ("unit", "seed"):
        m = r["resample"] == unit
        r.loc[m, "p_holm"] = holm(r.loc[m, "p"].to_numpy())
    r.to_csv(OUT / "phase_tests.csv", index=False)
    for unit in ("unit", "seed"):
        print(unit, "Holm 유의(<0.05):", int((r[r["resample"] == unit].p_holm < 0.05).sum()), "/", int((r["resample"] == unit).sum()))
    return r


if __name__ == "__main__" and len(__import__("sys").argv) == 1:
    main()


# ---------------------------------------------------------------------------
# 사전 등록 검증의 가설 검정 (5.4~5.5절): 판단 시점 단위 쌍체 부트스트랩, 도시(LaDe)·시나리오(Olist) 층화
# 실행: python scripts/47_phase_tests.py prereg  → outputs/prereg_tests.csv
# ---------------------------------------------------------------------------
from scipy.stats import spearmanr  # noqa: E402

DOMAINS = {  # 파일, (censored, 완료 건만, 확정 표본 분류기), 이질성 열, 층 열
    "boston": ("boston311_rq1.csv", ("censored", "arrived", "known"), "het_dept", None),
    "olist": ("olist_future_prereg.csv", ("aft_censored", "aft_delivered_only", "clf_known"), "het_region", "scenario"),
    "lade": ("lade_rq1.csv", ("censored", "arrived", "known"), "het_region", "city"),
    "meituan": ("meituan_rq1.csv", ("censored", "arrived", "known"), "het_region", "day"),
}


def prereg_stats(g, c, a, k):
    pk, pc = g[f"pcoc|{k}"] - 1, g[f"pcoc|{c}"] - 1
    dauc = g[f"auc|{c}"] - g[f"auc|{a}"]
    return {
        "H1a known PCOC-1": pk.mean(),
        "H1b |PCOC-1| known - censored": (pk.abs() - pc.abs()).mean(),
        "H2 dBrier arrived-censored": (g[f"brier|{a}"] - g[f"brier|{c}"]).mean(),
        "H3 dAUC censored-arrived": dauc.mean(),
        "H4 spearman(het, dAUC)": spearmanr(g["het"], dauc, nan_policy="omit")[0],
        "extra dAUC censored-known": (g[f"auc|{c}"] - g[f"auc|{k}"]).mean(),
    }


def wide(d, het):
    keys = [x for x in ("scenario", "city", "day", "tau", "L") if x in d.columns]
    w = d.pivot_table(index=keys, columns="model", values=["auc", "brier", "pcoc"])
    w.columns = [f"{m}|{mdl}" for m, mdl in w.columns]
    w["het"] = d.groupby(keys)[het].first()
    return w.reset_index()


def prereg_tests(domain, frame=None, rng=None, models=None, drop_nan_het=True):
    """drop_nan_het=True: 원고 결과. H4 의 이질성 지표를 계산할 수 없는 판단 시점(LaDe 상하이 2개)을
    모든 검정에서 뺀다. False 는 전체 판단 시점(민감도)."""
    fname, mods, het, strat = DOMAINS[domain]
    c, a, k = models or mods
    d = pd.read_csv(RES / fname) if frame is None else frame
    rng = rng or np.random.default_rng(0)
    w = wide(d, het)
    if drop_nan_het:
        w = w[w.het.notna()]
    rows = []
    for L, g in ([(np.nan, w)] if "L" not in w else list(w.groupby("L"))):
        g = g.reset_index(drop=True)
        est = prereg_stats(g, c, a, k)
        strata = g[strat].to_numpy() if strat else np.zeros(len(g))
        idx_by = [np.flatnonzero(strata == s) for s in np.unique(strata)]
        bs = {t: [] for t in est}
        for _ in range(B):
            idx = np.concatenate([rng.choice(ix, len(ix)) for ix in idx_by])
            for t, v in prereg_stats(g.iloc[idx], c, a, k).items():
                bs[t].append(v)
        for t, v in est.items():
            b = np.asarray(bs[t])
            rows.append(dict(domain=domain, L=L, test=t, est=v, lo=np.nanquantile(b, .025),
                             hi=np.nanquantile(b, .975), n_dates=len(g)))
    return pd.DataFrame(rows)


if __name__ == "__main__" and len(__import__("sys").argv) > 1 and __import__("sys").argv[1] == "prereg":
    out = pd.concat([prereg_tests(dm, drop_nan_het=dn).assign(all_dates=not dn) for dn in (True, False)
                     for dm in DOMAINS])
    out.to_csv(OUT / "prereg_tests.csv", index=False)
    print(out.round(4).to_string())


# ---------------------------------------------------------------------------
# 학습 창이 겹치는 판단 시점의 의존을 반영한 민감도 (심사 의견 대응)
#  - 이동 블록 부트스트랩: 층(도시·시나리오·날짜) 안에서 시간순으로 길이 b 의 연속 블록을 뽑는다.
#    b 는 학습 창이 겹치는 판단 시점 수에 맞춘다: Boston 3(90일 창, 월별), Olist 5(확장 창, 주별),
#    LaDe 1(24시간 창, 이틀 간격, 겹침 없음 → 2 도 함께), Meituan 3(2시간 창, 매시).
#  - 겹치지 않는 부분집합: Boston 3개월마다, Meituan 2시간마다(창이 겹치지 않음).
# 실행: python scripts/47_phase_tests.py block → outputs/prereg_tests_block.csv
# ---------------------------------------------------------------------------
BLOCKS = {"boston": (3,), "olist": (5,), "lade": (1, 2), "meituan": (3,)}


def block_boot_tests(domain, b, rng, subset=None):
    fname, (c, a, k), het, strat = DOMAINS[domain]
    w = wide(pd.read_csv(RES / fname), het)
    w = w[w.het.notna()] if domain == "lade" else w
    if "L" in w:
        w = w[w.L == w.L.min()]
    w = w.sort_values([x for x in (strat, "tau") if x]).reset_index(drop=True)
    if subset is not None:
        w = subset(w).reset_index(drop=True)
    strata = w[strat].to_numpy() if strat else np.zeros(len(w))
    idx_by = [np.flatnonzero(strata == s) for s in np.unique(strata)]
    est = prereg_stats(w, c, a, k)
    bs = {t: [] for t in est}
    for _ in range(B):
        idx = []
        for ix in idx_by:
            n = len(ix)
            bb = min(b, n)
            starts = rng.integers(0, n - bb + 1, size=int(np.ceil(n / bb)))
            idx.append(np.concatenate([ix[s:s + bb] for s in starts])[:n])
        for t, v in prereg_stats(w.iloc[np.concatenate(idx)], c, a, k).items():
            bs[t].append(v)
    return pd.DataFrame([dict(domain=domain, block=b, subset=subset is not None, test=t, est=v,
                              lo=np.nanquantile(bs[t], .025), hi=np.nanquantile(bs[t], .975), n_dates=len(w))
                         for t, v in est.items()])


if __name__ == "__main__" and len(__import__("sys").argv) > 1 and __import__("sys").argv[1] == "block":
    rng = np.random.default_rng(0)
    parts = [block_boot_tests(dm, b, rng) for dm, bs_ in BLOCKS.items() for b in bs_]
    every3 = lambda w: w.iloc[::3]
    every2h = lambda w: w[pd.to_datetime(w.tau).dt.hour % 2 == 0]
    parts += [block_boot_tests("boston", 1, rng, subset=every3), block_boot_tests("meituan", 1, rng, subset=every2h)]
    out = pd.concat(parts)
    out.to_csv(OUT / "prereg_tests_block.csv", index=False)
    print(out[out.test.str.startswith(("H3", "H2", "H1b"))].round(4).to_string())
