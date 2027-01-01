"""E5 반합성 요약: 드리프트별 모형 평균과 K 대비 ΔAUC(시드 군집 부트스트랩 95% 구간).
사용: python scripts/79_e5_semi_summary.py  →  outputs/e5_semi_summary.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

O = Path(__file__).resolve().parents[1] / "outputs"
d = pd.read_csv(O / "e5_semi.csv")
piv = d.pivot_table(index=["drift", "seed", "tau"], columns="model", values="auc")
rng = np.random.default_rng(0)
rows = []
for dr, g in piv.groupby(level="drift"):
    for m in ["mature", "wK_02", "ipcw_C", "censored", "dth_dl"]:
        v = (g[m] - g["known"]).groupby(level="seed").mean().to_numpy()
        bs = [rng.choice(v, len(v)).mean() for _ in range(4000)]
        mm = d[(d.drift == dr) & (d.model == m)]
        rows.append(dict(drift=dr, model=m, auc=mm.auc.mean(), pcoc=mm.pcoc.mean(), dauc_vs_K=v.mean(),
                         lo=np.quantile(bs, .025), hi=np.quantile(bs, .975)))
    k = d[(d.drift == dr) & (d.model == "known")]
    rows.append(dict(drift=dr, model="known", auc=k.auc.mean(), pcoc=k.pcoc.mean()))
s = pd.DataFrame(rows)
s.to_csv(O / "e5_semi_summary.csv", index=False)
print(s.round(4).to_string(index=False))
