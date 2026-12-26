"""일곱 데이터 비교의 Holm 보정(결과를 본 뒤 추가). 부트스트랩 표준오차의 정규근사 양측 p → results/followup/e15_holm.csv"""
import pandas as pd
from scipy.stats import norm
s = pd.read_csv("results/followup/e15_summary.csv").set_index("set"); out = []
for c in ("WK", "WM"):
    p = pd.Series(2 * norm.sf((s[c] / s[c + "_se"]).abs()), index=s.index).sort_values(); m = 0
    for i, (n, v) in enumerate(p.items()): m = max(m, min(1, v * (len(p) - i))); out.append(dict(contrast=c, set=n, est=s.loc[n, c], p=v, p_holm=m))
r = pd.DataFrame(out); r.to_csv("results/followup/e15_holm.csv", index=False); print(r.round(4).to_string(index=False))
