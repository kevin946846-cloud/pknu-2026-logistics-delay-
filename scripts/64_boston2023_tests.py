"""Boston 311 2023~2025 사전 등록 가설 G1~G4 검정 (docs/preregistration_boston2023.md).

G1: dth_dl AUC > known, G2: dth_dl Brier < known, G3: censored AUC > arrived,
G4: 확률 임계 정책(φ = 0.5, c = 0.05) 비용 절감률 dth_dl > known.
판단 시점 단위 쌍체 부트스트랩 4,000회 95% 구간, 단측 판정(구간이 0 을 넘는지), Holm 보정은 양측 부트스트랩 p 에.

사용: python scripts/64_boston2023_tests.py [결과 CSV] [건별 예측 parquet]
출력: outputs/boston2023_tests.csv
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
B = 4000
rng = np.random.default_rng(2026)


def _cost():
    spec = importlib.util.spec_from_file_location("c44", str(HERE / "44_cost_sim.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def holm(p):
    p = np.asarray(p, float)
    o, adj, run = np.argsort(p), np.empty(len(p)), 0.0
    for i, j in enumerate(o):
        run = max(run, min(1.0, (len(p) - i) * p[j]))
        adj[j] = run
    return adj


def boot(v):
    bs = v[rng.integers(0, len(v), size=(B, len(v)))].mean(axis=1)
    lo, hi = np.quantile(bs, [0.025, 0.975])
    return v.mean(), lo, hi, min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()) + 1 / B)


def main(res, pred):
    r = pd.read_csv(res)
    w = r.pivot_table(index="tau", columns="model", values=["auc", "brier", "pcoc"])
    p = pd.read_parquet(pred)
    c44 = _cost()
    sav = {}
    for tau, g in p.groupby("tau"):
        y, base = g.y.to_numpy(), g.y.mean()
        sav[tau] = {m: 1 - c44.policy_cost(y, g[m].to_numpy(), 0.05, 0.5, "threshold") / base
                    for m in ("dth_dl", "known", "censored", "arrived")}
    s = pd.DataFrame(sav).T
    tests = [("G1", "AUC dth_dl − known", (w["auc"]["dth_dl"] - w["auc"]["known"]).to_numpy(), +1),
             ("G2", "Brier known − dth_dl (+ = hazard better)", (w["brier"]["known"] - w["brier"]["dth_dl"]).to_numpy(), +1),
             ("G3", "AUC censored − arrived", (w["auc"]["censored"] - w["auc"]["arrived"]).to_numpy(), +1),
             ("G4", "saving dth_dl − known (c = 0.05)", (s.dth_dl - s.known).to_numpy(), +1)]
    rows = []
    for g, name, v, _ in tests:
        mean, lo, hi, pv = boot(v)
        rows.append(dict(hypothesis=g, contrast=name, n_dates=len(v), mean=mean, lo=lo, hi=hi, p=pv,
                         supported=bool(lo > 0)))
    t = pd.DataFrame(rows)
    t["p_holm"] = holm(t.p)
    t.to_csv(ROOT / "outputs/boston2023_tests.csv", index=False)
    print(t.round(4).to_string(index=False))
    print("mean AUC", w["auc"].mean().round(3).to_dict())
    print("median PCOC", w["pcoc"].median().round(2).to_dict())
    print("mean saving c=0.05", s.mean().round(3).to_dict())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "outputs/boston2023_prereg.csv"),
         sys.argv[2] if len(sys.argv) > 2 else str(ROOT / "outputs/pred_boston2023.parquet"))
