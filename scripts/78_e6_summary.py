"""E6 요약: 교차 AUC 의 (censored − arrived)_드리프트 − (censored − arrived)_무드리프트, 시드 군집 부트스트랩, Holm.
사용: python scripts/78_e6_summary.py  →  outputs/e6_prop2_tests.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

O = Path(__file__).resolve().parents[1] / "outputs"
d = pd.read_csv(O / "e6_prop2_exp.csv")
d["gap"] = d.cross_cens - d.cross_arr
base = d[d.factor == 1.0].set_index(["share", "weeks", "seed"]).gap
pop = pd.read_csv(O / "e6_prop2_pop.csv").set_index(["share", "factor", "weeks"]).did
rng = np.random.default_rng(0)
rows = []
for (sh, fac, wk), g in d[d.factor > 1].groupby(["share", "factor", "weeks"]):
    v = (g.set_index("seed").gap - base.loc[(sh, wk)]).to_numpy()
    bs = np.array([rng.choice(v, len(v)).mean() for _ in range(10000)])
    p = min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))
    rows.append(dict(share=sh, factor=fac, weeks=wk, did=v.mean(), lo=np.quantile(bs, .025), hi=np.quantile(bs, .975), p=p,
                     pop_did=pop.get((sh, fac, wk), np.nan), gap_nodrift=base.loc[(sh, wk)].mean(), n_seeds=len(v)))
s = pd.DataFrame(rows).sort_values("p").reset_index(drop=True)
m = len(s)
adj = np.maximum.accumulate([min(1, (m - i) * p) for i, p in enumerate(s.p)])
s["p_holm"] = adj
s["supported"] = (s.p_holm < 0.05) & (s.did > 0)
s = s.sort_values(["share", "factor", "weeks"])
s.to_csv(O / "e6_prop2_tests.csv", index=False)
print(s.round(4).to_string(index=False))
