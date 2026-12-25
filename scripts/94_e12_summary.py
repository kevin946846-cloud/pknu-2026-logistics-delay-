"""E12 요약(docs/plan_E12_clock_proxy.md). 기준값: results/followup/e10_by_tau.csv (dth_dl 등록 값, dth_closed E10).
간극 = AUC(dth_dl) − AUC(dth_closed). 판단 시점 쌍체 차의 연속 블록 부트스트랩 95% 구간(블록 3, B = 4000).
출력: results/followup/e12_summary.csv
"""
import numpy as np
import pandas as pd

B, SEED, BLOCK = 4000, 20261226, 3
OUT = "results/followup"


def mbb(x, rng):
    x = np.asarray(x, float)
    n = len(x)
    nb = int(np.ceil(n / BLOCK))
    st = rng.integers(0, max(n - BLOCK + 1, 1), size=(B, nb))
    idx = np.minimum((st[:, :, None] + np.arange(BLOCK)[None, None, :]).reshape(B, -1)[:, :n], n - 1)
    m = x[idx].mean(1)
    return x.mean(), np.quantile(m, .025), np.quantile(m, .975)


def main():
    rng = np.random.default_rng(SEED)
    e10 = pd.read_csv(f"{OUT}/e10_by_tau.csv")
    e10["tau"] = e10["tau"].astype(str)
    rows = []
    for data in ("boston", "meituan"):
        d = pd.read_csv(f"outputs/e12_{data}.csv")
        d["tau"] = d["tau"].astype(str)
        base = e10[e10.data == data].set_index("tau")[["dth_dl", "dth_closed"]]
        for v, g in d.groupby("variant"):
            w = g.pivot_table(index="tau", columns="model", values="auc").join(base, rsuffix="_base", how="inner")
            gap_v = w["dth_dl"] - w["dth_closed"]
            gap_b = w["dth_dl_base"] - w["dth_closed_base"]
            for name, x in (("gap_base", gap_b), ("gap_variant", gap_v), ("P1_gap_change", gap_v - gap_b),
                            ("drop_closed", w["dth_closed_base"] - w["dth_closed"]),
                            ("drop_dl", w["dth_dl_base"] - w["dth_dl"]),
                            ("P2_drop_closed_minus_dl", (w["dth_closed_base"] - w["dth_closed"]) - (w["dth_dl_base"] - w["dth_dl"]))):
                m, lo, hi = mbb(x.to_numpy(), rng)
                rows.append(dict(data=data, variant=v, quantity=name, n_tau=len(x), mean=m, lo=lo, hi=hi))
            pc = g.pivot_table(index="tau", columns="model", values="pcoc").mean()
            rows.append(dict(data=data, variant=v, quantity="pcoc_mean_dl", n_tau=len(w), mean=pc["dth_dl"]))
            rows.append(dict(data=data, variant=v, quantity="pcoc_mean_closed", n_tau=len(w), mean=pc["dth_closed"]))
    r = pd.DataFrame(rows)
    r.to_csv(f"{OUT}/e12_summary.csv", index=False)
    print(r.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
