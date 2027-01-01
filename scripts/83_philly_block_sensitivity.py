"""E7 사후 민감도(등록 외): 학습 창 90일(약 13주)이 겹치므로 이동 블록 길이를 13주·26주로 늘린 구간과, 연도별 P1.
등록한 주 분석(블록 3, scripts/82)은 그대로 둔다.
사용: python scripts/83_philly_block_sensitivity.py  →  outputs/philly_block_sensitivity.csv
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
O = HERE.parent / "outputs"
spec = importlib.util.spec_from_file_location("t82", str(HERE / "82_philly_tests.py"))
t82 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(t82)  # 82번이 tests 사전과 mbb 를 만든다(주 분석 파일도 다시 쓰지만 값은 같다)
rows = []
for L in (3, 13, 26):
    for k, v in t82.tests.items():
        bs = t82.mbb(v, L=L)
        lo, hi = np.quantile(bs, [.025, .975])
        rows.append(dict(block=L, test=k, mean=v.mean(), lo=lo, hi=hi,
                         p_two_sided=min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))))
s = pd.DataFrame(rows)
a = t82.auc.copy()
a["year"] = a.index.str[:4]
yr = (a.dth_dl - a.mature).groupby(a.year).agg(["mean", "size"]).reset_index().rename(columns={"mean": "P1_mean", "size": "n"})
s.to_csv(O / "philly_block_sensitivity.csv", index=False)
yr.to_csv(O / "philly_P1_by_year.csv", index=False)
print(s.round(4).to_string(index=False)); print(yr.round(4).to_string(index=False))
