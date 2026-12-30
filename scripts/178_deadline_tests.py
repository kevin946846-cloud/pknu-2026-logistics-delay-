"""E44 판정. DC 는 166번의 계산을 그대로 쓰고(입력 폴더와 출력 이름만 바꿈), 나머지는 163번과 같은 블록 부트스트랩 → results/tuned/e44_tests.csv, e44_by_tau.csv, e44_choice.csv, e44_cities.csv"""
from pathlib import Path
import numpy as np, pandas as pd
base, out = pd.read_csv("results/tuned/main/e15_by_tau.csv"), []  # 주 분석과 같은 판단 시점만 쓴다(Philadelphia 는 격주 98회)
for n, b in (("boston", 3), ("boston2023", 3), ("philly", 7)):
    d = pd.read_csv(f"fixed/results/followup/e44_{n}.csv").sort_values("tau"); d = d[d.tau.astype(str).str[:10].isin(set(base[base.set == n].tau.astype(str).str[:10]))]; o = dict(set=n, n_tau=len(d), n=int(d.n.sum()), W=d.auc_W.mean())
    for c, x in (("WK", d.auc_W - d.auc_K), ("WM", d.auc_W - d.auc_M)):
        x = x.to_numpy(); J = len(x); s = np.random.default_rng(20261224).integers(0, J - b + 1, (4000, int(np.ceil(J / b)))); v = x[(s[..., None] + np.arange(b)).reshape(4000, -1)[:, :J]].mean(1); o[c], o[c + "_lo"], o[c + "_hi"] = x.mean(), *np.quantile(v, [.025, .975])
    out.append(o)
pd.DataFrame(out).to_csv("results/tuned/e44_cities.csv", index=False); print(pd.DataFrame(out).round(4).T.to_string())
p = Path(__file__).parent / "166_dc311_current_tests.py"; x = p.read_text(); a, b = '"e40/*"', 'f"e40{s}'; assert x.count(a) == 1 and x.count(b) == 3
exec(compile(x.replace(a, '"e44/*"').replace(b, 'f"e44{s}'), str(p), "exec"), {"__file__": str(p), "__name__": "__main__"})
