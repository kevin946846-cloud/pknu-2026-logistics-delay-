"""E4 요약: 표본 배수별 censored − arrived, censored − arrived_matched ΔAUC, 시드 군집 부트스트랩 95% 구간.
판정(docs/plan_E3_E8.md): m = 8 에서 censored − arrived 구간 상한 < 0.002 이면 '유한 표본 몫'.
사용: python scripts/76_e4_summary.py  →  outputs/e4_summary.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

O = Path(__file__).resolve().parents[1] / "outputs"
rng = np.random.default_rng(0)
rows = []
for variant, f in (("original", "e4_finite_sample.csv"), ("permuted_arrival", "e4_permuted.csv")):
  d = pd.read_csv(O / f)
  piv = d.pivot_table(index=["mult", "seed", "tau"], columns="model", values="auc")
  for m, g in piv.groupby(level="mult"):
    for ref in ("arrived", "arrived_matched"):
        v = (g["censored"] - g[ref]).groupby(level="seed").mean().to_numpy()
        bs = [rng.choice(v, len(v)).mean() for _ in range(4000)]
        rows.append(dict(variant=variant, mult=m, comparison=f"censored-{ref}", mean=v.mean(), lo=np.quantile(bs, .025), hi=np.quantile(bs, .975),
                         n_seeds=len(v), auc_censored=g["censored"].mean(), auc_ref=g[ref].mean()))
s = pd.DataFrame(rows)
s.to_csv(O / "e4_summary.csv", index=False)
print(s.round(4).to_string(index=False))
