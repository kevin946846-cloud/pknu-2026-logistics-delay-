"""기한 상대 이산시간 위험 모형(dth_dl) 대 확정 표본 분류기(known)·중도절단 AFT(censored) 요약, 네 데이터.

입력: outputs/deadline_hazard_{boston,meituan,olist}.csv (scripts/57), results/followup/lade_deadline_hazard.csv (scripts/46),
      사전 등록 결과(boston311_rq1.csv, meituan_rq1.csv L = 2, olist_future_prereg.csv 시나리오 A, lade_rq1.csv L = 24).
판단 시점 단위 쌍체 부트스트랩(LaDe 는 도시 층화) 95% 구간.
출력: outputs/deadline_hazard_summary.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R, O = ROOT / "results/followup", ROOT / "outputs"
rng = np.random.default_rng(2026)


def pick(f, *cands):
    for c in cands:
        if (c / f).exists():
            return pd.read_csv(c / f)
    raise FileNotFoundError(f)


def dth(h):
    """dth_dl 행만, 판단 시점마다 하나(known 은 사전 등록 결과의 값을 쓴다: 같은 시드로 다시 맞춘 값과 같다)."""
    return h[h.model == "dth_dl"].drop_duplicates("tau", keep="last")


def load():
    out = {}
    h = dth(pick("deadline_hazard_boston.csv", O, R))
    c = pick("boston311_rq1.csv", R)
    c = c[c.model.isin(["censored", "known"])]
    out["Boston 311"] = pd.concat([h, c[["tau", "model", "auc", "brier", "pcoc"]]]).assign(stratum="all")
    h = dth(pick("deadline_hazard_olist.csv", O, R))
    c = pick("olist_future_prereg.csv", R)
    c = c[(c.scenario == "A") & c.model.isin(["aft_censored", "clf_known"])]
    c = c.assign(model=c.model.map({"aft_censored": "censored", "clf_known": "known"}))
    out["Olist (A)"] = pd.concat([h, c[["tau", "model", "auc", "brier", "pcoc"]]]).assign(stratum="all")
    h = dth(pick("deadline_hazard_meituan.csv", O, R))
    c = pick("meituan_rq1.csv", R)
    c = c[(c.L == 2) & c.model.isin(["censored", "known"])]
    out["Meituan"] = pd.concat([h, c[["tau", "model", "auc", "brier", "pcoc"]]]).assign(stratum="all")
    h = pick("lade_deadline_hazard.csv", R)
    h = h[h.model.isin(["known", "dth_dl"])]
    c = pick("lade_rq1.csv", R)
    c = c[(c.L == 24) & (c.model == "censored")]
    d = pd.concat([h[["city", "tau", "model", "auc", "brier", "pcoc"]], c[["city", "tau", "model", "auc", "brier", "pcoc"]]])
    out["LaDe-P"] = d.rename(columns={"city": "stratum"})
    return out


def boot(diff, strata, B=4000):
    idx = [np.flatnonzero(strata == s) for s in np.unique(strata)]
    bs = np.array([np.concatenate([diff[rng.choice(i, len(i))] for i in idx]).mean() for _ in range(B)])
    return diff.mean(), *np.quantile(bs, [0.025, 0.975])


def main():
    rows = []
    for name, d in load().items():
        d["key"] = d.stratum.astype(str) + "|" + d.tau.astype(str)
        w = d.pivot_table(index="key", columns="model", values=["auc", "brier", "pcoc"])
        w = w.dropna(subset=[("auc", m) for m in ("known", "dth_dl", "censored")])
        strata = np.array([k.split("|")[0] for k in w.index])
        row = dict(data=name, n_dates=len(w))
        for m in ("dth_dl", "known", "censored"):
            row[f"auc_{m}"] = w["auc"][m].mean()
            row[f"pcoc_{m}"] = w["pcoc"][m].median()
        for metric, sign in (("auc", 1), ("brier", -1)):
            for ref in ("known", "censored"):
                mean, lo, hi = boot(sign * (w[metric]["dth_dl"] - w[metric][ref]).to_numpy(), strata)
                row[f"d{metric}_vs_{ref}"] = f"{mean:+.3f} [{lo:+.3f}, {hi:+.3f}]"
        rows.append(row)
    s = pd.DataFrame(rows)
    s.to_csv(O / "deadline_hazard_summary.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(s.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
