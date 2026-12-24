"""Boston 311 2018~2025 연도별 분류기 대비 비교 (재학습 없음, 사후 분석).

boston311_rq1.csv(2018~2022), deadline_hazard_boston.csv(위험 모형), boston2023_prereg.csv(2023~2025)를 합쳐
연도별 censored − known, dth_dl − known 의 AUC 평균과 이동 블록(길이 3) 부트스트랩 95% 구간, 이긴 횟수를 낸다.
사용: python scripts/66_boston_yearly.py [결과 폴더, 기본 results/followup]  →  outputs/boston_yearly_vs_classifier.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results/followup"
rng = np.random.default_rng(2026)


def mbb(v, L=3, B=4000):
    n, k, out = len(v), int(np.ceil(len(v) / L)), []
    for _ in range(B):
        st = rng.integers(0, max(n - L + 1, 1), k)
        out.append(v[np.concatenate([np.arange(x, min(x + L, n)) for x in st])[:n]].mean())
    return np.quantile(out, [0.025, 0.975])


a = pd.read_csv(R / "boston311_rq1.csv").pivot_table(index="tau", columns="model", values="auc")
h = pd.read_csv(R / "deadline_hazard_boston.csv")
a["dth_dl"] = h[h.model == "dth_dl"].drop_duplicates("tau", keep="last").set_index("tau").auc
b = pd.read_csv(R / "boston2023_prereg.csv").pivot_table(index="tau", columns="model", values="auc")
d = pd.concat([a, b]).sort_index()
d["year"] = d.index.str[:4]
rows = []
for yr, g in list(d.groupby("year")) + [("2018-2022", d[d.year < "2023"]), ("2023-2025", d[d.year >= "2023"])]:
    r = dict(period=yr, n=len(g), auc_known=g["known"].mean())
    for m in ("censored", "dth_dl"):
        v = (g[m] - g["known"]).to_numpy()
        lo, hi = mbb(v)
        r.update({f"{m}_minus_known": v.mean(), f"{m}_lo": lo, f"{m}_hi": hi, f"{m}_wins": int((v > 0).sum())})
    rows.append(r)
t = pd.DataFrame(rows)
t.to_csv(ROOT / "outputs/boston_yearly_vs_classifier.csv", index=False)
print(t.round(3).to_string(index=False))
