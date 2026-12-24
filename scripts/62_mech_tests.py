"""기제 분리 실험 검정 (scripts/55 의 mech 출력).

칸 = 약속 기간(per_case / common) × 드리프트(none / uniform δ=2 / regional δ=2), s = 1, 시드 10 × 판단 4.
ΔAUC = censored − arrived (같은 AFT). 시드 단위 평균을 단위로
  (1) 칸별 ΔAUC, (2) 같은 시드에서의 대비 '지역 − 없음', '균일 − 없음'
의 평균과 시드 부트스트랩 95% 구간, 양측 부트스트랩 p 에 Holm 보정을 한다.

사용: python scripts/62_mech_tests.py outputs/semi_mech.csv  →  outputs/semi_mech_tests.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

B = 10000
rng = np.random.default_rng(2026)


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj, run = np.empty_like(p), 0.0
    for i, j in enumerate(o):
        run = max(run, min(1.0, (len(p) - i) * p[j]))
        adj[j] = run
    return adj


def stat(v):
    idx = rng.integers(0, len(v), size=(B, len(v)))
    bs = v[idx].mean(axis=1)
    lo, hi = np.quantile(bs, [0.025, 0.975])
    p = min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()) + 1 / B)
    return v.mean(), lo, hi, p


def main(f):
    d = pd.read_csv(f)
    w = d.pivot_table(index=["e_mode", "drift", "seed", "tau"], columns="model", values=["auc", "brier"])
    dauc = (w["auc"]["censored"] - w["auc"]["arrived"]).groupby(level=["e_mode", "drift", "seed"]).mean()
    dbri = (w["brier"]["arrived"] - w["brier"]["censored"]).groupby(level=["e_mode", "drift", "seed"]).mean()
    rows = []
    for metric, s in (("dAUC", dauc), ("dBrier", dbri)):
        for e_mode in ("per_case", "common"):
            for drift in ("none", "uniform", "regional"):
                v = s.loc[(e_mode, drift)].to_numpy()
                rows.append(dict(metric=metric, e_mode=e_mode, contrast=drift, n_seed=len(v),
                                 **dict(zip(("mean", "lo", "hi", "p"), stat(v)))))
            for drift in ("uniform", "regional"):
                a, b = s.loc[(e_mode, drift)], s.loc[(e_mode, "none")]
                v = (a - b.reindex(a.index)).to_numpy()
                rows.append(dict(metric=metric, e_mode=e_mode, contrast=f"{drift} - none", n_seed=len(v),
                                 **dict(zip(("mean", "lo", "hi", "p"), stat(v)))))
        # 약속 기간 효과: 무드리프트에서 건별 − 공통
        a, b = s.loc[("per_case", "none")], s.loc[("common", "none")]
        v = (a - b.reindex(a.index)).to_numpy()
        rows.append(dict(metric=metric, e_mode="per_case - common", contrast="none", n_seed=len(v),
                         **dict(zip(("mean", "lo", "hi", "p"), stat(v)))))
    r = pd.DataFrame(rows)
    for m, g in r.groupby("metric"):
        r.loc[g.index, "p_holm"] = holm(g.p)
    out = str(Path(f).with_name(Path(f).stem + "_tests.csv")) if "results/followup" not in f else "outputs/semi_mech_tests.csv"
    r.to_csv(out, index=False)
    with pd.option_context("display.width", 200):
        print(r.round(4).to_string(index=False))


if __name__ == "__main__":
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    default = next((str(p) for p in (root / "outputs/semi_mech.csv", root / "results/followup/semi_mech.csv") if p.exists()),
                   str(root / "results/followup/semi_mech.csv"))
    main(sys.argv[1] if len(sys.argv) > 1 else default)
