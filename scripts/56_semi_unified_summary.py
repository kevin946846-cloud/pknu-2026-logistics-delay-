"""통일 프로토콜 반합성 결과 요약 (scripts/55 출력).

칸마다 ΔAUC(중도절단 − 완료만), ΔBrier(완료만 − 중도절단)를 시드 단위 군집
부트스트랩 95% 구간과 함께 낸다. 양측 부호 검정 p 값에 Holm 보정을 한다.

사용: python scripts/56_semi_unified_summary.py outputs/semi_unified_phase.csv outputs/semi_unified_other.csv
출력: outputs/semi_unified_summary.csv
"""
import sys

import numpy as np
import pandas as pd

B = 4000
rng = np.random.default_rng(2026)


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for i, j in enumerate(o):
        run = max(run, min(1.0, (len(p) - i) * p[j]))
        adj[j] = run
    return adj


def summarise(df, keys):
    out = []
    for key, g in df.groupby(keys, dropna=False):
        p = g.pivot_table(index=["seed", "tau"], columns="model", values=["auc", "brier"])
        d_auc = (p["auc"]["censored"] - p["auc"]["arrived"]).groupby(level="seed").mean()
        d_bri = (p["brier"]["arrived"] - p["brier"]["censored"]).groupby(level="seed").mean()
        n = len(d_auc)
        idx = rng.integers(0, n, size=(B, n))
        row = dict(zip(keys, key if isinstance(key, tuple) else (key,)))
        for name, v in (("dauc", d_auc.values), ("dbrier", d_bri.values)):
            bs = v[idx].mean(axis=1)
            row[name] = v.mean()
            row[name + "_lo"], row[name + "_hi"] = np.quantile(bs, [0.025, 0.975])
            # 양측 부트스트랩 p: 0 을 넘는 쪽의 비율 × 2
            row[name + "_p"] = min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()) + 1 / B)
        row["n_seed"] = n
        out.append(row)
    return pd.DataFrame(out)


def main():
    frames = []
    for f in sys.argv[1:]:
        d = pd.read_csv(f)
        for exp, g in d.groupby("exp"):
            keys = [c for c in ("exp", "drift", "scenario", "delta", "s", "rate", "scale_rule")
                    if c in g and g[c].notna().any()]
            frames.append(summarise(g, keys))
    s = pd.concat(frames, ignore_index=True)
    for exp, g in s.groupby("exp"):
        s.loc[g.index, "dauc_p_holm"] = holm(g["dauc_p"])
    s.to_csv("outputs/semi_unified_summary.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(s.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
