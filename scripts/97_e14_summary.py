"""E14 요약(docs/plan_E14_equal_tuning.md). 판단 시점 쌍체 차의 연속 블록 부트스트랩(블록 3, B = 4000).
출력: results/followup/e14_summary.csv
"""
import numpy as np
import pandas as pd

B, SEED, BLOCK = 4000, 20261226, 3


def mbb(x, rng):
    x = np.asarray(x, float)
    n = len(x)
    nb = int(np.ceil(n / BLOCK))
    st = rng.integers(0, max(n - BLOCK + 1, 1), size=(B, nb))
    idx = np.minimum((st[:, :, None] + np.arange(BLOCK)[None, None, :]).reshape(B, -1)[:, :n], n - 1)
    m = x[idx].mean(1)
    return x.mean(), np.quantile(m, .025), np.quantile(m, .975)


rng = np.random.default_rng(SEED)
rows = []
for data in ("boston", "meituan"):
    d = pd.read_csv(f"outputs/e14_{data}.csv")
    d.to_csv(f"results/followup/e14_{data}.csv", index=False)
    w = d.pivot(index="tau", columns="model")
    for name, col in (("tuned", "auc_tuned"), ("registered", "auc_reg")):
        diff = w[(col, "hazard")] - w[(col, "mature")]
        m, lo, hi = mbb(diff.to_numpy(), rng)
        rows.append(dict(data=data, setting=name, n_tau=len(diff), auc_hazard=w[(col, "hazard")].mean(),
                         auc_mature=w[(col, "mature")].mean(), diff=m, lo=lo, hi=hi, wins=int((diff > 0).sum())))
    for model in ("hazard", "mature"):
        g = d[d.model == model]
        rows.append(dict(data=data, setting=f"gain_from_tuning_{model}", n_tau=len(g),
                         diff=(g.auc_tuned - g.auc_reg).mean(), chosen_mode=g.chosen.mode().iloc[0],
                         share_registered=float((g.chosen == "(63, 300)").mean())))
r = pd.DataFrame(rows)
r.to_csv("results/followup/e14_summary.csv", index=False)
print(r.round(4).to_string(index=False))
