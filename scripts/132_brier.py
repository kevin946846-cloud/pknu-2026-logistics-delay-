"""표본별 Brier 점수(결과를 본 뒤 추가, 새 학습 없음). e15_by_tau.csv 의 판단 시점별 값을 AUC 와 같은 이동 블록 부트스트랩으로 비교한다.
출력: results/followup/e15_brier.csv"""
import importlib.util
import numpy as np, pandas as pd
s = importlib.util.spec_from_file_location("s100", "scripts/100_e15_summary.py"); m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
t = pd.read_csv(f"{m.R}/e15_by_tau.csv"); rng = np.random.default_rng(m.SEED); rows = []
for name in ["boston", "boston2023", "philly", "meituan", "olist2018", "olist2017", "lade"]:
    g = t[t["set"] == name]; o = dict(set=name, n_tau=len(g), **{x: g["brier_" + x].mean() for x in "WMKD"})
    for a, b in (("W", "K"), ("W", "M"), ("M", "K")):
        est, lo, hi, *_ = m.ci(g.assign(x=g["brier_" + a] - g["brier_" + b]), "x", m.BLOCK[name], rng); o.update({a + b: est, a + b + "_lo": lo, a + b + "_hi": hi})
    rows.append(o)
r = pd.DataFrame(rows); r.to_csv(f"{m.R}/e15_brier.csv", index=False); print(r.round(4).to_string())
